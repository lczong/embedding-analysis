"""centroid owns its CLI, dependencies and step execution."""
from ...runtime import Artifacts, parser_for


def main(argv=None):
    parser = parser_for('centroid independent workflow', ['metrics', 'visualization', 'metric-plots'])
    parser.add_argument('--ks', type=int, nargs='+')
    args = parser.parse_args(argv)
    args.method = None  # Centroid visualization is an embedding distance heatmap.
    job = Artifacts(parser, args, 'centroid', table_patterns=['metrics.csv','centroid_nae_by_family.csv'] if args.step=='metrics' else (), table_names={})
    settings = job.cfg['experiments']['centroid']
    removed = {'space', 'min_family_size', 'k_cap', 'embedding_normalize'} & settings.keys()
    if removed:
        parser.error(f'Remove obsolete centroid settings: {sorted(removed)}; centroid uses L2 native embeddings, all families, fixed k')
    if args.ks is not None:
        if args.step != 'metrics':
            parser.error('--ks applies to metrics; plots inherit its configuration')
        settings['ks'] = args.ks
    if args.step == 'metrics':
        if args.input:
            parser.error('Centroid metrics reads train embeddings, not an upstream --input')
        from ...artifacts import input_fingerprints
        route = job.cfg['routes'][job.route]
        subset = {**job.cfg, 'routes': {job.route: {'datasets': {'train': route['datasets']['train']}}},
                  'metadata': {**job.cfg['metadata'], 'files': {'train': job.cfg['metadata']['files']['train']}}}
        job.extra['inputs'] = input_fingerprints(subset)
        job.source = job.route
    elif args.step == 'visualization':
        job.input('centroid', ['metrics'], plotting=True)
    elif args.step == 'metric-plots':
        job.input('centroid', ['metrics'], plotting=True)
    if job.cached(): return job.dest
    if args.step == 'metrics':
        from .compute import compute_metrics
        compute_metrics(job.cfg, job.source, job.dest)
    elif args.step == 'visualization':
        from .plotting import plot_visualization
        plot_visualization(job.source, job.cfg, job.dest)
    elif args.step == 'metric-plots':
        from .plotting import plot_metrics
        plot_metrics(job.source, job.cfg, job.dest)
    return job.finish()
