"""Independent numerical checks of alpha=1 Gaussian lifts and cap inverses.

Only auxiliary-model moments are tested; this does not assert that real path
samples follow this family or replace the separately measured second moment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "temp" / "alpha1_geometry_audit_20261006"
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
ETA = np.diag([1, -1, -1, -1])


def gaussian_lifts():
    rng = np.random.default_rng(20261006)
    records = []
    count = 500_000
    for mean in (np.array([1., 0, 0, 0]), np.array([1., .2, -.3, .4]),
                 np.array([1.7, .6, .2, 1.3])):
        covariance = (mean[0]*np.eye(2)+np.einsum("i,ijk->jk", mean[1:], PAULI))/2
        factor = np.linalg.cholesky(covariance)
        noise = (rng.standard_normal((count, 2))+1j*rng.standard_normal((count, 2)))/np.sqrt(2)
        spinor = noise @ factor.T
        samples = np.column_stack((np.sum(abs(spinor)**2, axis=1), *(
            np.einsum("ni,ij,nj->n", spinor.conj(), pauli, spinor).real
            for pauli in PAULI)))
        residual = samples.mean(axis=0)-mean
        standard_error = samples.std(axis=0, ddof=1)/np.sqrt(count)
        invariant = mean @ ETA @ mean
        expected_covariance = np.outer(mean, mean)-invariant*ETA/2
        measured_covariance = np.cov(samples, rowvar=False)
        query = np.array([.6, 0, .8])
        x = float(query @ mean[1:])
        root = np.sqrt(invariant+x*x)
        response = (root+x)**2/(4*root)
        positive = np.maximum(samples[:, 1:] @ query, 0)
        response_z = (positive.mean()-response)/(positive.std(ddof=1)/np.sqrt(count))
        records.append(dict(mean=mean.tolist(), mean_error_in_standard_errors=(
            residual/standard_error).tolist(), cosine_error_in_standard_errors=float(response_z),
            covariance_max_absolute_error=float(abs(measured_covariance-expected_covariance).max())))
        assert max(abs(residual/standard_error)) < 6
        assert abs(response_z) < 6
    return records


def cap_inverses():
    nodes, weights = leggauss(192)
    phi = 2*np.pi*np.arange(768)/768
    records = []
    for cut, mean in ((0., [1., .2, .1, .4]), (.4, [1., .2, 0, .65]),
                      (.4, [1., .2, 0, .45]), (-.4, [1., .3, 0, -.2]),
                      (.7, [1., .1, 0, .85])):
        mean = np.asarray(mean)
        normal = np.array([cut, 0, 0, 1])/np.sqrt(1-cut*cut)
        q = -mean @ ETA @ normal
        d = np.sqrt(mean @ ETA @ mean+q*q)
        natural = mean/(d*(d-q))-(d-q)*normal/(q*d)
        z = cut+(nodes+1)*(1-cut)/2
        radius = np.sqrt(1-z*z)
        ux = radius[:, None]*np.cos(phi)
        uy = radius[:, None]*np.sin(phi)
        uz = np.broadcast_to(z[:, None], ux.shape)
        directions = np.stack((ux, uy, uz), axis=-1)
        potential = natural[0]-directions @ natural[1:]
        assert potential.min() > 0
        solid_weights = weights[:, None]*(1-cut)/2*(2*np.pi/len(phi))
        partition_direct = np.sum(solid_weights/potential**2)
        partition_closed = 2*np.pi*q*(d-q)
        energy_weights = 2*solid_weights/potential**3/partition_direct
        recovered = np.r_[energy_weights.sum(),
                          np.einsum("ij,ijk->k", energy_weights, directions)]
        error = float(abs(recovered-mean).max())
        records.append(dict(cut=cut, mean=mean.tolist(), natural=natural.tolist(),
            potential_minimum=float(potential.min()),
            partition_relative_error=float(abs(partition_direct/partition_closed-1)),
            moment_max_absolute_error=error))
        assert error < 1e-9
        assert abs(partition_direct/partition_closed-1) < 1e-9
    return records


def main():
    report = dict(gaussian_lifts=gaussian_lifts(), cap_inverses=cap_inverses())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numerical.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(gaussian_max_mean_z=max(max(abs(np.array(case[
        "mean_error_in_standard_errors"]))) for case in report["gaussian_lifts"]),
        gaussian_max_cosine_z=max(abs(case["cosine_error_in_standard_errors"])
            for case in report["gaussian_lifts"]),
        cap_max_moment_error=max(case["moment_max_absolute_error"]
            for case in report["cap_inverses"])), indent=2))


if __name__ == "__main__":
    main()
