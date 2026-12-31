"""Proper motion, parallax and distance of a cluster from the catalogue of Hunt & Reffert (2023), as start values for membership.py.

TERMINOLOGY: VizieR = catalogue service of the CDS; J/A+A/673/A114 = the catalogue of 7167 clusters found in Gaia DR3.
WORKFLOW: 1) ask VizieR for the name (internet and the package astroquery needed); 2) print the values.
EXAMPLE: python literature_lookup.py UPK_185
"""
from __future__ import annotations

from .. import gmm as GMM
from ._terminal import finish, options, show, write

# ===================== RUN SETTINGS =====================
CLUSTER = ''                        # name as in the catalogue, with _ for a space
# ========================================================


def run(name: str) -> dict:
    return GMM.hunt_reffert_prefill(name)


def main(argv=None):
    ap = options(__doc__, 'name of the cluster', CLUSTER, has_figures=False)
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no cluster name')
    r = run(a.input)
    t = show(f'Hunt & Reffert (2023): {a.input}', [('distance', r['distance_pc'], 'pc'), ('parallax', r['plx'], 'mas'), ('pmRA', r['pmRA'], 'mas/yr'), ('pmDE', r['pmDE'], 'mas/yr'), ('not found', ', '.join(r['missing']) or '-')])
    write(t, a.out, f'{a.name or a.input}_literature.csv')


if __name__ == '__main__':
    finish(main)
