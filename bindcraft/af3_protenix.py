import contextlib
import copy
import json
import tempfile

import jax
import numpy as _np
import torch
import jax.numpy as jnp

from bindcraft.af2_pytorch import align_prediction_to_target_template
from bindcraft.loss import DesignLoss
from bindcraft.prediction import DifferentiableProteinPredictor
from bindcraft.protein import A, AMINO_ACIDS, ATOM_INDEX, ATOM_NAMES, Protein, ProteinStates, ResidueFlags, StructurePrediction, StructurePredictions, has_residue_flag, real_residue_mask

# Protenix imports
from bindcraft.sequence_optimization import sequence_features_from_logits
from bindcraft.settings import PROTENIX_POOL  # noqa: F401  (re-exported: the pool is declared where configs are resolved)
from protenix.data.constants import PRO_STD_RESIDUES, PROTEIN_AATYPE_DENSE_ATOM_TO_ATOM37, PROTEIN_COMMON_ONE_TO_THREE, STD_RESIDUES_WITH_GAP
from protenix.data.inference.infer_dataloader import get_inference_dataloader
from protenix.data.template.template_featurizer import Templates
from protenix.model.protenix import update_input_feature_dict
from protenix.model.sample_confidence import calculate_normalization, calculate_ptm, get_bin_centers, get_bin_params
from protenix.utils.torch_utils import autocasting_disable_decorator, to_device
from runner.batch_inference import get_default_runner, preprocess_input


# af2's AMINO_ACIDS order is alphabetical by three-letter code, and so is protenix's
# PRO_STD_RESIDUES, so this is the identity permutation; kept explicit because nothing enforces
# that and a reordering upstream would otherwise corrupt sequences silently.
BINDCRAFT_TO_PROTENIX_RESTYPE = [PRO_STD_RESIDUES[PROTEIN_COMMON_ONE_TO_THREE[amino_acid]] for amino_acid in AMINO_ACIDS]
TEMPLATE_GAP_RESTYPE = STD_RESIDUES_WITH_GAP['-']



def available_attention_backend() -> str | None:
    """Protenix defaults both triangle kernels to cuequivariance (configs_base.py:129), which
    needs the cuequivariance_torch wheel; 'torch' is its own fallback (triangular/layers.py:476).
    Probed rather than configured, because which one works is a property of the install."""
    import importlib.util
    return None if importlib.util.find_spec('cuequivariance_torch') is not None else 'torch'


def target_template_features(arrays: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """protenix's five template features, built from the target coordinates bindcraft already holds.

    Without these the target is folded from single sequence, which it cannot be: measured on
    hPDL1, target pLDDT 0.45 and CA RMSD 14.1-14.5 A against its own crystal, unmoved by
    recycling (Protenix FINDINGS.md #5 reports the same for hIL2R, and #6 that a template fixes
    it). protenix's own route is proteinChain.templatesPath, which wants a single-chain mmCIF per
    chain plus a kalign binary; none of that is needed, because TemplateEmbedder.forward
    (pairformer.py:1016) only asks whether 'template_aatype' is in the feature dict, and
    protenix_base_default_v1.0.0 already carries the trained embedder (n_blocks=2,
    configs_model_type.py:90). So the whole mechanism is these five arrays.

    The templated set is af2's: TEMPLATE and not DESIGN, the same per-residue mask
    align_prediction_to_target_template superposes on (af2.py:90). Everything else - the binder,
    padding, designed target positions - is a gap restype with an empty mask, exactly as
    TemplateFeatures.empty_template_features writes an absent template.

    Not cached: ~14 ms at 175 tokens and ~90 ms at 515 against a ~10 s forward, and caching it
    would have to be invalidated whenever a stage hands back moved target coordinates.
    """
    flags = arrays['flags']
    templated = (has_residue_flag(flags, ResidueFlags.TEMPLATE)
                 & ~has_residue_flag(flags, ResidueFlags.DESIGN)).detach().cpu().numpy()

    restype = _np.where(
        templated,
        _np.take(BINDCRAFT_TO_PROTENIX_RESTYPE, arrays['sequence'].detach().cpu().numpy().argmax(-1)),
        TEMPLATE_GAP_RESTYPE,
    ).astype(_np.int32)
    atom_mask = arrays['atom_mask'].detach().cpu().numpy().astype(_np.float32) * templated[:, None]
    atoms = arrays['atoms'].detach().cpu().numpy().astype(_np.float32) * atom_mask[..., None]

    # atom37 -> protenix's dense layout, as TemplateFeatures.fix_template_features does it.
    # bindcraft's ATOM_NAMES is protenix's ATOM37 element for element, so this is a pure gather.
    # Slots past a residue's atom count map to atom37 index 0 ('N'), but only the N/CA/C/CB slots
    # are ever read downstream (pseudo_beta_fn, compute_template_unit_vector), so the duplicates
    # never reach a feature. Do not "fix" it: the indices have to match protenix's table.
    dense = _np.take(PROTEIN_AATYPE_DENSE_ATOM_TO_ATOM37, restype, axis=0)
    dense_mask = _np.take_along_axis(atom_mask, dense, axis=1)
    dense_atoms = _np.take_along_axis(atoms, dense[..., None], axis=1) * dense_mask[..., None]

    features = Templates(
        aatype=restype[None],
        atom_positions=dense_atoms[None],
        atom_mask=dense_mask[None],
    ).as_protenix_dict()

    # as_data_dict's three raw arrays ride along in as_protenix_dict's output; the trunk reads
    # only template_aatype and the four 2D features, and protenix.py:513 drops them all after it.
    # template_aatype has to be int64: as_protenix_dict types it np.int32, and the embedder
    # one-hots it (pairformer.py:1077), which rejects anything but a LongTensor.
    return {
        name: torch.from_numpy(_np.ascontiguousarray(value)).to(
            torch.int64 if name == 'template_aatype' else torch.float32)
        for name, value in features.items() if name != 'template_atom_positions'
    }


def complex_residue_arrays(protein_complex: dict[str, Protein[A]]) -> dict[str, A]:
    chains = [protein_complex[name] for name in sorted(protein_complex)]
    device = chains[0].sequence.device
    return {
        "sequence": torch.cat([chain.sequence.float() for chain in chains]),
        "atoms": torch.cat([chain.atoms.float() for chain in chains]),
        "atom_mask": torch.cat([chain.atom_mask.float() for chain in chains]),
        "flags": torch.cat([chain.flags for chain in chains]),
        "residue_index": torch.cat([chain.residue_index.long() for chain in chains]),
        "asym_id": torch.cat(
            [
                torch.full((len(chain),), index + 1, dtype=torch.long, device=device)
                for index, chain in enumerate(chains)
            ]
        ),
    }



def torch_to_jax(array: torch.Tensor):
    """numpy has no bfloat16, so widen only that dtype.

    Casting unconditionally would turn flags (uint8) and residue_index (int32) into
    float32, and has_residue_flag's `flags & flag` (protein.py:61) rejects floats.
    """
    if array.dtype == torch.bfloat16:
        array = array.float()
    return jnp.asarray(array.detach().cpu().numpy())


def nested_map(obj, f):
    if isinstance(obj, torch.Tensor) or isinstance(obj, jax.Array):
        return f(obj)

    if isinstance(obj, dict):
        return {
            k: nested_map(v, f) for k,v in obj.items()
        }

    if isinstance(obj, StructurePrediction):
        return StructurePrediction(
            protein_complex=nested_map(obj.protein_complex, f),
            metrics=nested_map(obj.metrics, f),
        )

    if isinstance(obj, Protein):
        return Protein(
            sequence=nested_map(obj.sequence, f),
            atoms=nested_map(obj.atoms, f),
            atom_mask=nested_map(obj.atom_mask, f),
            flags=nested_map(obj.flags, f),
            residue_index=nested_map(obj.residue_index, f),
        )

    raise ValueError(f'Mapping for object {type(obj)} is not implemented.')


def iptm_scores(pae_prob: torch.Tensor, has_frame: torch.Tensor, asym_id: torch.Tensor, min_bin: float, max_bin: float, no_bins: int, token_mask: torch.Tensor | None=None, eps: float=1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """calculate_iptm (sample_confidence.py:813) with the per-token vector handed back too.

    Protenix computes that vector at sample_confidence.py:868 and then drops it in the
    `.max(dim=-1)` on the next line. af2 returns it: confidence.predicted_tm_score's
    `return_per_alignment` is what sequence_optimization.py:155 reads as 'iptm_per_residue',
    and without it that resampler silently falls back to uniform interface weights.

    Masked rather than sliced, so the vector keeps one entry per token the way af2's does;
    protenix slices `pae_prob` by token_mask and would return a shortened one.
    """
    has_frame = has_frame.bool()
    if token_mask is None:
        token_mask = torch.ones_like(has_frame)
    token_mask = token_mask.bool()

    scored = has_frame & token_mask
    if scored.sum() == 0:
        tokens = has_frame.shape[-1]
        return torch.zeros((), device=pae_prob.device), torch.zeros(tokens, device=pae_prob.device)

    # the normalization is over the scored tokens only, matching protenix's post-slice N_d
    ptm_norm = calculate_normalization(int(token_mask.sum()))
    bin_center = get_bin_centers(min_bin, max_bin, no_bins).to(pae_prob.device)
    per_bin_weight = 1 / (1 + (bin_center / ptm_norm) ** 2)

    token_token_ptm = (pae_prob * per_bin_weight).sum(dim=-1)
    pair_mask = (asym_id[None, :] != asym_id[:, None]) & token_mask[None, :] & token_mask[:, None]
    per_token = (token_token_ptm * pair_mask).sum(dim=-1) / (eps + pair_mask.sum(dim=-1))

    return per_token[scored].max(), per_token




class ProtenixDesignModel(DifferentiableProteinPredictor):
    #sequence_gradients takes reference_predictions and discards it (the TODO below), so
    #campaign.py's refuse_induced_fit_without_reference_support rejects induced-fit campaigns
    #on this backend instead of running them with the binder-alone reference missing.
    supports_reference_predictions = False

    def __init__(self, models, data_dir, num_recycle, amino_acid_bias, device="cuda",
                 key=None, dropout=True, attention_backend=None, target_template=True, trunk_only=False,
                 confidence_stop_gradient=True, detach_coordinates=False, diffusion_steps=24):
        self.device = device
        self.data_dir = data_dir
        self.num_recycle = 1 if num_recycle is None else int(num_recycle)
        self._dropout = bool(dropout)
        self.trunk_only = trunk_only

        # Where the confidence terms are allowed to reach the trunk from. Protenix ships
        # stop_gradient: True in the confidence_head block (configs_base.py:353), which detaches
        # s_inputs/s_trunk/z_trunk inside ConfidenceHead.forward - the head is trained that way,
        # behind a mini-rollout with the trunk frozen (protenix.py main_train_loop). x_pred_coords
        # is NOT detached, so as shipped a design run does backpropagate the confidence terms,
        # but only through the diffusion rollout. The two switches are the other cells of that
        # square: confidence_stop_gradient=False lets the head talk to the trunk directly (out of
        # the distribution its weights were fit in, which is the experiment), and
        # detach_coordinates=True is the boltzdesign1-style cut, which also removes the backward
        # pass through the diffusion steps entirely.
        self.confidence_stop_gradient = bool(confidence_stop_gradient)
        self.detach_coordinates = bool(detach_coordinates)
        # the Euler steps the diffusion rollout takes per design round; the dominant per-step
        # cost, and with the trunk detached from the head the rollout only serves the
        # coordinate-reading losses
        self.diffusion_steps = int(diffusion_steps)
        #af2.py:307 holds a PRNGKey and splits it; openfold's Dropout reads torch's global
        #RNG and takes no generator (dropout.py has no generator argument), so the key seeds
        #a Generator we own and advance ourselves, one draw per forward. Kept on the host so
        #it is device-independent: it only ever produces python ints.
        self.generator = torch.Generator()
        self.key = key
        # the same per-amino-acid bias vector af2.py:314 builds, as a torch tensor
        self.amino_acid_bias = None if not amino_acid_bias else torch.as_tensor(
            [amino_acid_bias.get(amino_acid, 0.0) for amino_acid in AMINO_ACIDS],
            dtype=torch.float32, device=self.device)

        # af2 templates the target on both paths (af2.py:192's target_template_features), and
        # without it protenix cannot fold the targets bindcraft is pointed at, so this matches
        # af2 by default. Turn it off to measure the single-sequence baseline.
        self.target_template = target_template

        self.models = models
        # campaign.py:81 and :82 test `model in design_model.model_families`, and af2.py:409 reads
        # family[0] to refuse monomer models on multi-chain complexes. Protenix is natively
        # multi-chain (explicit asym_id per chain), so every model it serves is a multimer one and
        # the chain-fusing renumbering af2 needs for its monomer models never applies.
        self.model_families: dict[str, tuple] = {model: ('multimer',) for model in models}
        self.runners = dict()

        # protenix defaults both triangle kernels to 'cuequivariance' (configs_base.py:129),
        # which needs the cuequivariance_torch wheel; 'torch' is its own pure-torch fallback
        # (triangular/layers.py:476) and is what runs where that wheel is absent.
        self.attention_backend = available_attention_backend() if attention_backend is None else attention_backend
        self.last_attention_backend = self.attention_backend

        self.feature_cache = {}
        self.layout_cache = {}

        for model_name in models:
            # InferenceRunner.init_model (runner/inference.py:145,179) already does both, but it
            # picks its own device from the dist wrapper, so this re-pins the weights to ours
            runner = self._protenix_runner(model_name)
            runner.model.to(device=self.device)
            runner.model.eval()
            self._set_dropout(runner.model, self.dropout)
            # self._set_dropout(model, self.dropout)

    def base_input_features(self, protein_complex, configs):
        protein_seqs = {}
        for chain_name, protein in protein_complex.items():
            seq = ''.join([AMINO_ACIDS[i] for i in protein.sequence.argmax(dim=-1)])
            if chain_name=='binder' or chain_name.startswith('binder_'):
                seq = 'X' * len(seq)
            protein_seqs[chain_name] = seq

        prot_data = [{
                "name": "bindcraft_temp",
                "covalent_bonds": [],
                "sequences": [
                    {
                        "proteinChain": {
                            "count": 1,
                            "sequence": protein_seqs[chain_name],
                            "modifications": []
                        }
                    }
                    for chain_name in sorted(protein_complex)
                ]
        }]

        prot_data_str = json.dumps(prot_data)

        if prot_data_str not in self.feature_cache:
            with tempfile.TemporaryDirectory() as p:
                json_file = f'{p}/temp_input.json'
                with open(json_file, 'w') as f:
                    f.write(prot_data_str)

                configs["input_json_path"] = preprocess_input(
                    json_file,
                    out_dir=p,
                    use_msa=False,
                    use_template=False,
                    use_rna_msa=False,
                )

                # inside the TemporaryDirectory: preprocess_input writes its expanded json
                # under out_dir and only hands back the path, which InferenceDataset
                # (infer_dataloader.py:83) opens when the dataloader is built
                dataloader = get_inference_dataloader(configs=configs)

                batch = next(iter(dataloader))
                data, atom_array, data_error_message = batch[0]
                assert not data_error_message, data_error_message

            self.feature_cache[prot_data_str] = (data, atom_array)

        data, atom_array = self.feature_cache[prot_data_str]

        # the cached entry is the featurizer's own dict, and both the sequence writes below and
        # to_device assign into it, so hand out a copy: without it step n's soft sequence would
        # be step n+1's starting point, and backward would run through a reused tensor
        data = copy.copy(data)
        data['input_feature_dict'] = copy.copy(data['input_feature_dict'])
        for name in ['restype', 'profile', 'msa']:
            data['input_feature_dict'][name] = data['input_feature_dict'][name].clone()

        return data, atom_array

    def protenix_input_features(self, protein_complex: dict[str, Protein[A]], configs, 
                    softmax_weight: float = 1.0,
                    one_hot_weight: float = 0.0,
                    temperature: float = 1.0,
                    logit_scale: float = 2.0,
                    amino_acid_bias: A | None = None,):

        data, atom_array = self.base_input_features(protein_complex, configs)

        input_features = data['input_feature_dict']
        input_features = to_device(input_features, self.device)

        assert input_features['restype'].shape[0] == sum(p.sequence.shape[0] for p in protein_complex.values())

        arrays = complex_residue_arrays(protein_complex)
        sequence, flags = arrays["sequence"], arrays["flags"]
        device = sequence.device
        scalar = lambda value: torch.as_tensor(_np.asarray(value), dtype=sequence.dtype, device=device)
        designed = has_residue_flag(flags, ResidueFlags.DESIGN)[:, None]

        sequence_features = torch.where(
            designed,
            sequence_features_from_logits(
                sequence,
                scalar(softmax_weight),
                scalar(one_hot_weight),
                scalar(temperature),
                scalar(logit_scale),
                amino_acid_bias,
            ),
            sequence,
        )

        sequence_profile = torch.where(
            designed,
            sequence_features_from_logits(
                sequence,
                scalar(softmax_weight),
                scalar(1.0),
                scalar(temperature),
                scalar(logit_scale),
                amino_acid_bias,
            ),
            sequence,
        )

        if self.target_template:
            # protenix.py:513 deletes every template_ key from the dict once the trunk is done,
            # so these go in on every forward, not once into the cached features
            input_features.update(to_device(target_template_features(arrays), self.device))

        token_offset = 0
        bindcraft_to_protenix_inds = torch.as_tensor(BINDCRAFT_TO_PROTENIX_RESTYPE, device=device)

        for chain_name in sorted(protein_complex):
            protein = protein_complex[chain_name]
            n_tokens = protein.sequence.shape[0]

            input_features['restype'][token_offset:token_offset+n_tokens, bindcraft_to_protenix_inds] = sequence_features[token_offset:token_offset+n_tokens]
            input_features['restype'][token_offset:token_offset+n_tokens, PRO_STD_RESIDUES["UNK"]] = 0

            input_features['profile'][token_offset:token_offset+n_tokens, bindcraft_to_protenix_inds] = sequence_profile[token_offset:token_offset+n_tokens]
            input_features['profile'][token_offset:token_offset+n_tokens, PRO_STD_RESIDUES["UNK"]] = 0

            input_features['msa'] = input_features['restype'].detach().argmax(-1)[None, :]

            token_offset += n_tokens

        return input_features, atom_array

    def prep_protein_states(self, protein_states: ProteinStates):
        chain_seqs = {}
        out_protein_states = {}

        jax_to_torch = lambda x: torch.as_tensor(_np.array(x, copy=True), device=self.device)

        for state_name, protein_state in protein_states.items():
            out_protein_states[state_name] = {}
            for chain, protein in protein_state.items():
                if chain not in chain_seqs:
                    chain_seqs[chain] = jax_to_torch(protein.sequence)
                    chain_seqs[chain].requires_grad_(True)

                out_protein_states[state_name][chain] = nested_map(protein, jax_to_torch)

                out_protein_states[state_name][chain].sequence = chain_seqs[chain]

        return out_protein_states, chain_seqs



    @property
    def dropout(self) -> bool:
        return self._dropout

    @dropout.setter
    def dropout(self, enabled: bool) -> None:
        """Re-arm the loaded models, because assigning the flag alone did nothing.

        `_set_dropout` used to be called only from __init__, while run_trajectory assigns
        `design_model.dropout = stage.dropout and settings['design_dropout']` before every
        stage - meaning the harden stage's intended "no dropout" never reached a Dropout
        module on either torch backend. af2.py has no such hole: it passes dropout through
        as an input feature, so its value is read per forward.
        """
        self._dropout = bool(enabled)
        for runner in self.runners.values():
            self._set_dropout(self._runner_model(runner), self._dropout)

    @staticmethod
    def _runner_model(runner):
        return runner.model

    def _set_dropout(self, model, enabled: bool) -> None:
        """Arm the trunk's rowwise dropout, which is what af2's design_dropout means here.

        Protenix's mc_dropout is not the analogue: get_pairformer_output sets z to zeros just
        before the recycling loop, so at N_cycle=1 - the design default - the only iteration drops
        out linear_no_bias_z_cycle(LayerNorm(zeros)), a constant that carries nothing about the
        input. It only becomes meaningful with recycling, and even then gradients reach the last
        cycle only.

        The real dropout is pairformer.py:178's `dropout_add_rowwise(z, tmu_update, self.p_drop,
        self.training)` - p=0.25 on the triangle updates, p=0.15 in the MSA module, at the rates
        the checkpoint was trained with. It is gated on the owning block's `training` flag, not on
        a Dropout submodule, so there is nothing to flip the way openfold's DropoutRowwise is
        flipped (af2_pytorch.py:422); the flag goes on the blocks that hold p_drop.

        Only those blocks, because `self.training` elsewhere in the trunk also selects
        training-time MSA subsampling cutoffs (pairformer.py:866) and turns off inference-only
        chunking above 2000 tokens / 5120 MSA rows (pairformer.py:420,490,877,901). Setting it
        broadly would quietly change MSA behaviour and memory, neither of which is dropout.
        """
        armed = 0
        for module in model.modules():
            if hasattr(module, 'p_drop') and float(getattr(module, 'p_drop')) > 0:
                module.training = bool(enabled)
                armed += 1
        return armed

    def _sample_design_model(self):
        return self.models[int(torch.randint(0, len(self.models), (), generator=self.generator))]

    def _protenix_runner(self, model_name='protenix_base_default_v1.0.0'):
        if model_name not in self.runners:
            self.runners[model_name] = get_default_runner(
                n_cycle=self.num_recycle,
                n_step=self.diffusion_steps,
                n_sample=1,
                dtype='bf16',
                model_name=model_name,
                use_msa=False,
                use_template=False,
                use_rna_msa=False,
                need_atom_confidence=True,
                **({} if self.attention_backend is None else {
                    'trimul_kernel': self.attention_backend,
                    'triatt_kernel': self.attention_backend,
                }),
            )
            self._configure_confidence_path(self.runners[model_name].model)

        return self.runners[model_name]

    def _configure_confidence_path(self, model):
        """Apply confidence_stop_gradient and detach_coordinates to a freshly built runner.

        stop_gradient is a plain attribute ConfidenceHead.forward reads each call, so setting it
        is enough. x_pred_coords has no such switch, so detaching it is a forward pre-hook on the
        head: protenix passes every confidence argument by keyword (protenix.py:600), and
        run_confidence_head's autocasting_disable_decorator wraps the module rather than
        replacing its __call__, so module hooks still fire.
        """
        head = getattr(model, 'confidence_head', None)
        if head is None:
            return
        head.stop_gradient = self.confidence_stop_gradient
        if not self.detach_coordinates:
            return

        def detach_predicted_coordinates(module, args, kwargs):
            coordinates = kwargs.get('x_pred_coords')
            return args, ({**kwargs, 'x_pred_coords': coordinates.detach()} if coordinates is not None else kwargs)

        head.register_forward_pre_hook(detach_predicted_coordinates, with_kwargs=True)

    def atom_layout(self, features, atom_array):
        """(token, atom37 column) for every atom of protenix's flat atom axis.

        protenix lays atoms out per residue in CCD order, so the axis is ragged and its
        per-residue length depends on the residue type (constants.py:414 RES_ATOMS_DICT);
        bindcraft's is a fixed 37 slots per residue (protein.py:33). The names coincide -
        protenix's ATOM37 (constants.py:1157) is bindcraft's ATOM_NAMES element for element -
        so the two layouts differ only by this scatter.

        Depends on the input json alone, never on the sequence being designed, so it is built
        once per complex: the python loop over atom names is ~4k iterations and would otherwise
        run on every forward.
        """
        token_idx = features["atom_to_token_idx"]
        key = id(atom_array)
        if key not in self.layout_cache:
            self.layout_cache[key] = torch.tensor(
                [ATOM_INDEX[str(name)] for name in atom_array.atom_name], dtype=torch.long)
        return token_idx, self.layout_cache[key].to(token_idx.device)

    def flat_atoms_to_37(self, features, atom_array, coordinates):
        n_tokens = features['restype'].shape[0]
        token_idx, column = self.atom_layout(features, atom_array)

        out = torch.zeros((n_tokens, len(ATOM_NAMES), 3), dtype=coordinates.dtype, device=coordinates.device)
        out_mask = torch.zeros((n_tokens, len(ATOM_NAMES)), device=coordinates.device, dtype=torch.bool)

        out_mask[token_idx, column] = True
        out[token_idx, column] = coordinates

        return out, out_mask

    def token_alpha_carbons(self, features, atom_array):
        """Flat-axis index of each token's CA, for reducing protenix's per-atom heads to
        per-residue metrics.

        af2's plddt and experimentally_resolved heads are already per-residue (the latter
        indexed at ATOM_INDEX['CA'], af2.py:221); protenix's are per-atom. Taken off
        atom_layout rather than features['plddt_m_rep_atom_mask'] on purpose: that mask selects
        protein CAs only, so with a ligand in the complex it is shorter than N_token and
        silently mis-slices (Protenix FINDINGS.md #8, #9).
        """
        n_tokens = features['restype'].shape[0]
        token_idx, column = self.atom_layout(features, atom_array)

        alpha_carbons = (column == ATOM_INDEX['CA']).nonzero(as_tuple=True)[0]
        index = torch.zeros(n_tokens, dtype=torch.long, device=column.device)
        index[token_idx[alpha_carbons]] = alpha_carbons
        resolved = torch.zeros(n_tokens, dtype=torch.bool, device=column.device)
        resolved[token_idx[alpha_carbons]] = True

        return index, resolved



    @contextlib.contextmanager
    def _forked_rng(self):
        """Draw the forward's dropout masks from our own stream, leaving the global RNG as it was."""
        devices = [torch.device(self.device)] if torch.device(self.device).type == 'cuda' else []
        step_seed = int(torch.randint(0, 2 ** 31 - 1, (), generator=self.generator))
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(step_seed)
            yield
        

    def protenix_prediction_metrics(self, prediction, interface_asym_ids, features, atom_array, token_mask, configs):
        """The metric dict af2.py:203 builds, from protenix's heads.

        Everything here is recomputed from the logits rather than read off
        prediction['summary_confidence']: compute_full_data_and_summary carries a
        @torch.no_grad() (sample_confidence.py:904), so those values are detached and the
        losses that consume plddt/pae/iptm would get no gradient.

        Bins come from the config rather than literals; of the four heads only pae needs a
        caveat - protenix bins it over [0, 32] (configs_base.py:417) where af2 used [0, 31],
        and loss.py:265,424 divide by that 31.0, so the normalized pae losses sit ~3% lower
        here than on the af2 backend.
        """
        metrics: dict[str, torch.Tensor] = {}
        pae_bins = get_bin_params(configs.loss.pae)

        if 'pae' in prediction:
            pae_probabilities = torch.softmax(prediction['pae'][0].float(), -1)
            pae = (pae_probabilities * get_bin_centers(**pae_bins).to(self.device)).sum(-1)
            metrics['pae'] = (pae + pae.T) / 2

            # token_mask is af2's seq_mask: calculate_ptm weights every token equally, so the
            # padding residues would otherwise drag ptm down (af2.py:218 passes seq_mask too)
            metrics['ptm'] = calculate_ptm(pae_probabilities, features['has_frame'], token_mask=token_mask, **pae_bins)
            metrics['iptm'], metrics['iptm_per_residue'] = iptm_scores(
                pae_probabilities, features['has_frame'], interface_asym_ids, token_mask=token_mask, **pae_bins)

        alpha_carbons, _ = self.token_alpha_carbons(features, atom_array)

        if 'plddt' in prediction:
            # [N_sample, N_atom, 50] of logits over [0, 1] (configs_base.py:410), so unlike
            # openfold's 0-100 plddt (af2_pytorch.py:627) this needs no rescaling - just the
            # bin-centre expectation, then the token's CA to match af2's per-residue head.
            plddt_bins = get_bin_params(configs.loss.plddt)
            atom_plddt = (torch.softmax(prediction['plddt'][0].float(), -1)
                          * get_bin_centers(**plddt_bins).to(self.device)).sum(-1)
            metrics['plddt'] = atom_plddt[alpha_carbons]

        # af2.py:221's metric. loss.py:228 (the 'experimentally_resolved' loss) indexes it, so
        # leaving it out makes that loss a KeyError on this backend. af3's head is a 2-way
        # classification per atom instead of af2's single logit, and class 1 is the resolved
        # one (model/loss.py:1043 one-hots coordinate_mask), hence softmax[..., 1] for af2's
        # sigmoid.
        if 'resolved' in prediction:
            resolved = torch.softmax(prediction['resolved'][0].float(), -1)[..., 1]
            metrics['experimentally_resolved_ca'] = resolved[alpha_carbons]

        # No conversion: protenix bins the distogram over [2.3125, 21.6875] in 64 bins
        # (configs_base.py:447), which is exactly the edge set loss.py:502 reconstructs, so
        # distogram_cce_loss and the contact losses transfer unchanged.
        if 'distogram' in prediction:
            metrics['distogram'] = prediction['distogram']

        return metrics

    def _forward_with_metrics(
        self,
        protein_states: ProteinStates,
        model: str | None = None,
        softmax_weight: float = 1.0,
        one_hot_weight: float = 0.0,
        temperature: float = 1.0,
        logit_scale: float = 2.0,
        trunk_only=False,
    ):
        protein_states, chain_seqs = self.prep_protein_states(protein_states)

        if model is None:
            model = self._sample_design_model()

        runner = self._protenix_runner(model)
        configs = runner.configs
        structure_predictions = {}

        for state_name, protein_complex in protein_states.items():
            features, atom_array = self.protenix_input_features(
                protein_complex,
                configs,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                self.amino_acid_bias,
            )

            

            with self._forked_rng():
                with torch.autocast(device_type=torch.device(self.device).type, dtype=torch.bfloat16, cache_enabled=False):
                    if not trunk_only:
                        prediction, _, _ = runner.model(
                            input_feature_dict=features,
                            label_full_dict=None,
                            label_dict=None,
                            mode="inference",
                            mc_dropout_apply_rate=0,
                        )
                    else:
                        # protenix.py:888-891 runs these two steps inside forward() before
                        # anything else, and get_pairformer_output assumes they already ran: it
                        # reads input_feature_dict['relp'] (protenix.py:213) and the
                        # AtomAttentionEncoder inside input_embedder reads the pad_info/d_lm/v_lm
                        # keys update_input_feature_dict adds. Omitting them is a KeyError.
                        features = runner.model.relative_position_encoding.generate_relp(
                            features
                        )
                        features = update_input_feature_dict(features)

                        _, _, z = runner.model.get_pairformer_output(
                            input_feature_dict=features,
                            N_cycle=configs.model.N_cycle,
                            inplace_safe=False,
                            chunk_size=None,
                            mc_dropout=False,
                        )


                        distogram = autocasting_disable_decorator(True)(runner.model.distogram_head)(
                            z
                        )

                        prediction = { 'distogram': distogram }
                        
            input_arrays = complex_residue_arrays(protein_complex)

            if 'coordinate' in prediction:
                final_atom_positions, final_atom_mask = self.flat_atoms_to_37(features, atom_array, prediction['coordinate'][0])
                aligned_atom_positions = align_prediction_to_target_template(
                    final_atom_positions,
                    final_atom_mask,
                    input_arrays["atoms"],
                    input_arrays["atom_mask"],
                    input_arrays["flags"],
                )
            else:
                # Trunk-only: no diffusion module ran, so there are no coordinates. The
                # StructurePrediction still has to carry a complex of the right shape, because
                # chain_residue_slices and every residue mask in loss.py are derived from it.
                # The atoms are a placeholder with an all-false mask, which is why
                # refuse_losses_without_coordinates (campaign.py) rejects a coordinate-reading
                # loss up front rather than letting it average over an empty mask.
                n_res = sum(len(protein) for protein in protein_complex.values())
                aligned_atom_positions = torch.zeros((n_res, len(ATOM_NAMES), 3), dtype=torch.float32, device=self.device)
                final_atom_mask = torch.zeros((n_res, len(ATOM_NAMES)), dtype=torch.bool, device=self.device)


            out_protein_complex = {}
            residue_offset = 0
            for chain in sorted(protein_complex):
                protein = protein_complex[chain]
                n_res = protein.atoms.shape[0]
                atoms = aligned_atom_positions[residue_offset:residue_offset+n_res]
                atom_mask = final_atom_mask[residue_offset:residue_offset+n_res]
                residue_offset += n_res
                
                out_protein_complex[chain] = Protein(
                    sequence=chain_seqs[chain],
                    atoms=atoms,
                    atom_mask=atom_mask,
                    flags=protein.flags,
                    residue_index=protein.residue_index,
                )

            interface_asym_ids = features["asym_id"].clone()
            res_offset = 0
            all_binders = all(k=='binder' or k.startswith('binder_') for k in protein_complex)
            for chain in sorted(protein_complex):
                n_res = protein_complex[chain].sequence.shape[0]
                if not all_binders and (chain=='binder' or chain.startswith('binder_')):
                    interface_asym_ids[res_offset:res_offset+n_res] = 1000
                res_offset += n_res

            metrics = self.protenix_prediction_metrics(
                prediction,
                interface_asym_ids,
                features,
                atom_array,
                real_residue_mask(input_arrays["flags"]),
                configs,
            )

            structure_predictions[state_name] = StructurePrediction(
                out_protein_complex, metrics
            )

        return structure_predictions, protein_states, chain_seqs


    def predict(
        self, protein_states: ProteinStates, model: str | None = None
    ) -> StructurePredictions:
        with torch.no_grad():
            structure_predictions, _, _ = self._forward_with_metrics(
                protein_states, model, one_hot_weight=1.0, trunk_only=False
            )

        structure_predictions = nested_map(structure_predictions, torch_to_jax)

        return structure_predictions

    def sequence_gradients(
        self,
        protein_states: ProteinStates,
        losses: dict[str, DesignLoss],
        model: str | None = None,
        softmax_weight: float = 1.0,
        one_hot_weight: float = 0.0,
        temperature: float = 1.0,
        logit_scale: float = 2.0,
        reference_predictions: StructurePredictions | None = None,
        compile_only=False,
    ) -> tuple[StructurePredictions, dict[str, A], A]:

        if compile_only:
            # TODO: Think whether i actually want to compile
            return {}, {}, jnp.array(0.0)

        # TODO: Use reference_predictions (dont know how they should be used yet). Until then
        # supports_reference_predictions is False and campaign.py refuses induced-fit campaigns
        # on this backend rather than running them with the reference quietly missing.


        structure_predictions, protein_states, chain_seqs = (
            self._forward_with_metrics(
                protein_states,
                model,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                trunk_only=self.trunk_only,
            )
        )

        weighted_losses = {
            name: entry.weight * entry.function(protein_states, structure_predictions)
            for name, entry in losses.items()
        }
        total_loss = sum(
            weighted_losses.values(), torch.tensor(0.0, device=self.device)
        )
        total_loss.backward()

        # af2.py:502 records each weighted term on the state's metrics, which is what the
        # trajectory log reads its per-loss columns from. Without this of2 campaigns logged a
        # total and nothing else, and the two backends could not be compared term by term.
        # The overwrite guard is af2.py:503's, kept so a loss named after a metric fails loudly
        # on this backend too rather than silently replacing the model's own value.
        for name, entry in losses.items():
            for state_name in (
                entry.required_states or structure_predictions.keys()
            ) & structure_predictions.keys():
                metrics = structure_predictions[state_name].metrics
                if name in metrics:
                    raise ValueError(
                        f"loss {name!r} would overwrite an existing metric on {state_name!r}"
                    )
                metrics[name] = weighted_losses[name].detach()

        sequence_gradients = {
            chain: seq.grad if seq.grad is not None else torch.zeros_like(seq)
            for chain, seq in chain_seqs.items()
        }

        structure_predictions = nested_map(structure_predictions, torch_to_jax)
        sequence_gradients = nested_map(sequence_gradients, torch_to_jax)
        total_loss = nested_map(total_loss, torch_to_jax)

        return structure_predictions, sequence_gradients, total_loss

