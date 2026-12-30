import numpy as np
import tensorflow as tf

from baselines.common import mpi_running_mean_std, tf_util


def test_update_without_mpi(monkeypatch):
    monkeypatch.setattr(mpi_running_mean_std, 'MPI', None)
    with tf.Graph().as_default(), tf.Session():
        rms = mpi_running_mean_std.RunningMeanStd(epsilon=0.0, shape=(2,))
        tf_util.initialize()
        samples = np.array([[1., 4.], [3., 8.], [5., 6.]])
        rms.update(samples[:1])
        rms.update(samples[1:])

        np.testing.assert_allclose(rms.mean.eval(), samples.mean(axis=0))
        np.testing.assert_allclose(rms.std.eval(), samples.std(axis=0), rtol=1e-6)
