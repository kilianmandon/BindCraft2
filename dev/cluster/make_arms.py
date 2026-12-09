"""Emit the campaign configs for the backend/detach/ablation grid, one file per target x arm.

Written as a generator rather than as dozens of hand-kept JSON files so that the arm
definitions live in one place and a target added later cannot silently get a different base.
Every arm on a target differs from every other only in the keys its own entry names.

    python dev/cluster/make_arms.py --out-dir dev/cluster/configs --seeds 12
    python dev/cluster/make_arms.py --out-dir dev/cluster/configs --targets hPDL1,hIL7RA --arms px_full,px_nosg

The grid answers four questions at once:

  backend       af2_1model / af2_5model / px_full / px_trunk - does the calibration gap
                reproduce away from hPDL1, and does AF2's model switching regularise (it lowered
                the own score and raised the external one on n=8, which is suggestive and no more)
  detach site   px_full / px_nosg / px_sgx / px_trunk - the four corners of "where can the
                confidence gradient reach the trunk from". Protenix ships stop_gradient on the
                trunk tensors and nothing on the coordinates, so as it stands the confidence
                terms reach the trunk only through the diffusion rollout
  adversariality px_noconf / af2_noconf - the confidence terms deleted outright. If Protenix's
                own i_pTM still climbs to ~0.92 with nothing optimising it, it is being carried
                by the structural terms through the shared pair representation, which is the
                hypothesis a gradient-share measurement cannot test: the confidence head reads
                the same z the distogram loss sharpens, so it can be driven to ceiling while
                contributing no gradient of its own
  yield         every arm runs its gates at 0.0 and keeps every trajectory, because the previous
                session's jax AF2 rank correlation went negative purely from six completed-but-
                failed trajectories that a gated count would have dropped in silence
"""
import argparse
import json
import os
import sys

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#the four confidence-head terms, 0.65 of the 2.95 total weight. build_losses drops a term whose
#weight is falsy (`if weight:`), so zeroing these removes them from the gradient entirely, while
#the own iptm/ptm keep being recorded per round because they come from the prediction metrics
#rather than from the loss dict.
CONFIDENCE_WEIGHTS = {'weights_binder_pae': 0, 'weights_interface_pae': 0,
                      'weights_iptm_loss': 0, 'weights_plddt_loss': 0}

#hPDL1 and hIL7RA ship with hotspots already; hIL7RA's coldspots are dropped, because coldspots
#are a mechanism nothing in this pipeline has characterised and this is not the run to introduce
#one. BHRF1 takes its hotspots from the BH3 groove of 2WH6, BBF-14 gets none - it is a de novo
#barrel with no native binder, so any epitope there would be invented.
TARGETS = ('hPDL1', 'hIL7RA', 'BHRF1', 'BBF14')

ARMS: dict[str, dict] = {
    'af2_1model':  {'design_model': 'af2_multimer', 'design_models': 1},
    'af2_5model':  {'design_model': 'af2_multimer', 'design_models': 5},
    'px_full':     {'design_model': 'protenix'},
    #trunk-only returns a distogram and a placeholder complex of zeroed atoms with an all-false
    #mask, so every coordinate- or confidence-reading loss has to go: campaign.py's
    #refuse_losses_without_coordinates rejects the campaign outright otherwise, and compactness
    #is in that set as well as the four confidence terms - it reads the binder's radius of
    #gyration, which on a zeroed atom array averages over an empty mask and feeds a meaningless
    #number into the gradient. What is left is the three distogram losses, so this arm is NOT
    #like-for-like with px_full: it answers "are distogram-only designs as good", which is the
    #question it is in the grid for, and not "what does detaching the confidence head cost".
    'px_trunk':    {'design_model': 'protenix', 'design_trunk_only': True,
                    'weights_compactness': 0, **CONFIDENCE_WEIGHTS},
    'px_nosg':     {'design_model': 'protenix', 'design_confidence_stop_gradient': False},
    'px_sgx':      {'design_model': 'protenix', 'design_detach_coordinates': True},
    'px_noconf':   {'design_model': 'protenix', **CONFIDENCE_WEIGHTS},
    'af2_noconf':  {'design_model': 'af2_multimer', 'design_models': 1, **CONFIDENCE_WEIGHTS},
}

#the bundle's schedule, kept so the new runs are comparable with the 82 endpoints already
#scored: 125 gradient rounds, no mutate stage, every gate open.
BASE: dict = {
    'modality': 'binder',
    'binder_lengths': [60, 60],
    'campaign_seed': 0,
    'desperation': False,
    'save_design_logits': True,
    'screen_steps': 50, 'refine_steps': 25, 'anneal_steps': 45, 'harden_steps': 5,
    'mutate_steps': 0,
    'min_plddt_screen': 0.0, 'min_plddt_refine': 0.0, 'min_plddt_anneal': 0.0,
    'min_plddt_harden': 0.0, 'min_plddt_mutate': 0.0, 'min_plddt_final': 0.0,
    'min_iptm_anneal': 0.0, 'min_iptm_harden': 0.0, 'min_iptm_mutate': 0.0, 'min_iptm_final': 0.0,
    'number_of_final_designs': 999,
    #hIL7RA ships coldspots and the other three targets do not, which would give that target a
    #ninth loss term (coldspot_repel) and make a cross-target comparison compare loss functions
    #as well as targets. Zeroed here rather than edited out of settings/target/hIL7RA.json,
    #which is a shipped default other campaigns rely on.
    'weights_coldspot_repel': 0, 'weights_binder_coldspot': 0, 'weights_binder_intra_coldspot': 0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--targets', default=','.join(TARGETS))
    parser.add_argument('--arms', default=','.join(ARMS))
    parser.add_argument('--seeds', type=int, default=12, help='trajectories per arm per target')
    parser.add_argument('--mpnn', type=int, default=4,
                        help='MPNN candidates per trajectory; 0 runs the trajectory stage only')
    parser.add_argument('--runs-root', default='runs')
    arguments = parser.parse_args()

    targets = [name for name in arguments.targets.split(',') if name]
    arms = [name for name in arguments.arms.split(',') if name]
    unknown = [name for name in arms if name not in ARMS]
    if unknown:
        parser.error(f'unknown arm(s) {", ".join(unknown)}; known: {", ".join(ARMS)}')

    os.makedirs(arguments.out_dir, exist_ok=True)
    written, absent = [], []
    for target in targets:
        if not os.path.exists(os.path.join(REPOSITORY_ROOT, 'settings', 'target', f'{target}.json')):
            absent.append(target)
        for arm in arms:
            name = f'{target}__{arm}'
            config = {**BASE, 'target': target, 'max_trajectories': arguments.seeds,
                      **({'trajectory_only': True} if not arguments.mpnn
                         else {'trajectory_only': False, 'sequence_candidates': arguments.mpnn,
                               'kept_sequences': arguments.mpnn}),
                      **ARMS[arm], 'campaign_name': name,
                      'project_folder': f'{arguments.runs_root}/{name}'}
            path = os.path.join(arguments.out_dir, f'{name}.json')
            with open(path, 'w') as config_file:
                json.dump(config, config_file, indent=2, sort_keys=True)
            written.append(path)

    print(f'{len(written)} config(s) -> {arguments.out_dir}  '
          f'({len(targets)} target(s) x {len(arms)} arm(s) x {arguments.seeds} seed(s) '
          f'= {len(written) * arguments.seeds} trajectories)')
    if absent:
        print(f'\nNOTE: no settings/target/<name>.json for: {", ".join(absent)}.', file=sys.stderr)
        print('      Those configs are written but will not run until the target is prepared '
              '(structure, chains, hotspots).', file=sys.stderr)


if __name__ == '__main__':
    main()
