"""Numerical regression checks. Run: python -m unittest -v test_schrodinger_tunnelling"""
import unittest
import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import schrodinger_tunnelling as st


class ScatteringTests(unittest.TestCase):
    def test_reference_transmission_and_conservation(self):
        for a in (0.3, 1.0, 2.0, 3.0):
            for E in (0.5, 5.0, 10.0-1e-9, 10.0, 10.0+1e-9, 16.0, 25.0):
                with self.subTest(E=E, a=a):
                    delta = st.V0-E
                    if delta > 0:
                        q = np.sqrt(delta)
                        ratio = np.sinh(q*a)/q
                    elif delta < 0:
                        p = np.sqrt(-delta)
                        ratio = np.sin(p*a)/p
                    else:
                        ratio = a
                    expected = 1/(1+st.V0**2*ratio**2/(4*E))
                    r, A, B, t = st.exact_coefficients(E, a)
                    self.assertAlmostEqual(abs(t)**2, expected, places=11)
                    self.assertAlmostEqual(abs(r)**2+abs(t)**2, 1.0, places=11)
                    k = np.sqrt(E)
                    C, S = st.barrier_basis(E, a)
                    np.testing.assert_allclose([A, B, A*C+B*S, A*delta*S+B*C],
                                               [1+r, 1j*k*(1-r), t, 1j*k*t],
                                               rtol=1e-9, atol=1e-10)

    def test_threshold_wavefunction_and_fd_convergence(self):
        E = st.V0
        r, A, B, t = st.exact_coefficients(E)
        x = np.linspace(0, st.WIDTH, 17)
        np.testing.assert_allclose(st.exact_psi(E,x), A+B*x, atol=1e-13)
        self.assertAlmostEqual(st.exact_T(E), 2/7, places=13)
        errors = []
        for n in (350, 700, 1400):
            _, psi = st.finite_differences(E,n)
            errors.append(abs(abs(psi[-1])**2-st.exact_T(E)))
        self.assertTrue(all(errors[i+1] < errors[i]/3.8 for i in (0,1)))

    def test_derivatives_and_interface_continuity(self):
        psi, d1, d2, n_in = st.make_model(8.0,"xfk")
        P = st.init([n_in,8,8,2],3)
        for x in (-1.2, 0.35, 2.3):
            h = 1e-4
            first = (psi(P,x+h)-psi(P,x-h))/(2*h)
            second = (psi(P,x+h)-2*psi(P,x)+psi(P,x-h))/h**2
            np.testing.assert_allclose(d1(P,x),first,atol=1e-7,rtol=1e-6)
            np.testing.assert_allclose(d2(P,x),second,atol=2e-7,rtol=2e-6)
        for edge in (0.,1.):
            self.assertLess(abs(psi(P,edge+1e-8)-psi(P,edge-1e-8)),1e-6)
            self.assertLess(abs(d1(P,edge+1e-8)-d1(P,edge-1e-8)),1e-6)

    def test_parameter_gradient_through_physics_loss(self):
        model = st.make_model(8.0,"xfk")
        psi,d1,d2,n_in = model
        P = st.init([n_in,4,2],2)
        residual,boundary = st.physics_terms(8.,psi,d1,d2)
        x = jnp.asarray([-2.7,-0.4,0.2,0.7,1.3,3.8])
        def loss(P):
            left,right = boundary(P)
            return jnp.mean(abs(residual(P,x))**2)+10*(abs(left)**2+abs(right)**2)
        flat,unravel = ravel_pytree(P)
        f = lambda z: loss(unravel(z))
        direction = np.random.default_rng(4).normal(size=flat.size)
        direction /= np.linalg.norm(direction)
        h = 1e-5
        numeric = (f(flat+h*direction)-f(flat-h*direction))/(2*h)
        automatic = jnp.dot(jax.grad(f)(flat),direction)
        np.testing.assert_allclose(automatic,numeric,rtol=1e-6,atol=1e-7)

    def test_interface_points_excluded_and_invalid_energy(self):
        # n=7 contains the right interface when a=1.5.
        x = st.interior_points(7,1.5)
        self.assertTrue(np.all(x!=0) and np.all(x!=1.5))
        for E in (0,-1,np.nan,np.inf):
            with self.assertRaises(ValueError): st.exact_T(E)

    def test_short_training_returns_status_and_independent_diagnostics(self):
        options = dict(width=4,depth=1,adam=1,lbfgs=1,n_validate=41)
        result = st.pinn(10.,n_col=20,**options)
        d = result['diagnostics']
        self.assertAlmostEqual(result['T_exact'],2/7,places=13)
        self.assertAlmostEqual(result['loss'],d['training_residual_mse']+d['bc_weighted'],places=9)
        self.assertEqual(result['optimizer']['lbfgs_iterations'],1)
        self.assertFalse(result['optimizer']['success'])
        self.assertIn('LIMIT',result['optimizer']['message'])
        self.assertEqual(d['validation_points'],41)
        fitted = st.supervised(10.,8,0.,**options)
        self.assertEqual(fitted['n_par'],result['n_par'])
        self.assertEqual(fitted['config']['inputs'],result['config']['inputs'])


if __name__ == '__main__':
    unittest.main()
