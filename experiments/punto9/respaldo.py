"""Respaldo autónomo: GridWorld, caracteristicas_posicion, Red y Adam en NumPy.

NO forma parte del punto 9. Está solo para poder ejecutar `controles.py` fuera
del repositorio. Replica la API mínima de `rlrs.envs`, `rlrs.aprox` y
`rlrs.redes`; si `rlrs` se puede importar, este archivo ni se toca.
"""

from __future__ import annotations

import numpy as np

ARRIBA, DERECHA, ABAJO, IZQUIERDA = 0, 1, 2, 3
_MOV = {ARRIBA: (-1, 0), DERECHA: (0, 1), ABAJO: (1, 0), IZQUIERDA: (0, -1)}
_PERP = {ARRIBA: (IZQUIERDA, DERECHA), ABAJO: (IZQUIERDA, DERECHA),
         DERECHA: (ARRIBA, ABAJO), IZQUIERDA: (ARRIBA, ABAJO)}


class GridWorld:
    """Rejilla 4x5, meta +1 en (0,4), trampa -1 en (1,4), muros (1,1) y (2,3)."""

    def __init__(self, n_rows=4, n_cols=5, walls=None, terminals=None,
                 start=(3, 0), step_reward=-0.04, noise=0.2, max_steps=100):
        self.n_rows, self.n_cols = n_rows, n_cols
        self.walls = set(walls) if walls is not None else {(1, 1), (2, 3)}
        self.terminals = dict(terminals) if terminals is not None else {
            (0, 4): 1.0, (1, 4): -1.0}
        self.start = start
        self.step_reward = step_reward
        self.noise = noise
        self.max_steps = max_steps
        self.n_actions = 4
        self.n_states = n_rows * n_cols
        self._rng = np.random.default_rng()
        self._pos = start
        self._t = 0

    def state_index(self, pos):
        return pos[0] * self.n_cols + pos[1]

    def state_pos(self, index):
        return divmod(int(index), self.n_cols)

    def is_wall(self, pos):
        return pos in self.walls

    def is_terminal(self, pos):
        return pos in self.terminals

    def _mover(self, pos, a):
        f, c = pos
        df, dc = _MOV[int(a)]
        destino = (f + df, c + dc)
        if not (0 <= destino[0] < self.n_rows and 0 <= destino[1] < self.n_cols):
            return pos
        if destino in self.walls:
            return pos
        return destino

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._pos = self.start
        self._t = 0
        return self.state_index(self._pos), {"pos": self._pos}

    def step(self, action: int):
        a = int(action)
        u = self._rng.random()
        if u < self.noise / 2:
            a = _PERP[a][0]
        elif u < self.noise:
            a = _PERP[a][1]
        self._pos = self._mover(self._pos, a)
        self._t += 1

        term = self.is_terminal(self._pos)
        r = self.terminals[self._pos] if term else self.step_reward
        trunc = (not term) and self._t >= self.max_steps
        return self.state_index(self._pos), float(r), term, trunc, {"pos": self._pos}


def caracteristicas_posicion(env: GridWorld):
    """[sesgo, fila/n_rows, columna/n_cols, 1 - dist/(n_rows+n_cols)]."""
    metas = [pos for pos, r in env.terminals.items() if r > 0]
    escala = float(env.n_rows + env.n_cols)

    def phi(s: int) -> np.ndarray:
        f, c = env.state_pos(s)
        d = min(abs(f - m[0]) + abs(c - m[1]) for m in metas) if metas else 0
        return np.array([1.0, f / env.n_rows, c / env.n_cols, 1.0 - d / escala])

    return phi


class Red:
    """MLP de una capa oculta con ReLU, adelante/atras a mano."""

    def __init__(self, tamanos, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.tamanos = tuple(tamanos)
        self.W, self.b = [], []
        for entra, sale in zip(self.tamanos[:-1], self.tamanos[1:]):
            self.W.append(rng.normal(0.0, np.sqrt(2.0 / entra), (entra, sale)))
            self.b.append(np.zeros(sale))
        self.gW = [np.zeros_like(w) for w in self.W]
        self.gb = [np.zeros_like(v) for v in self.b]
        self._cache = None

    def adelante(self, x: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(x, dtype=float))
        h, activaciones, preactivaciones = X, [X], []
        for i in range(len(self.W) - 1):
            z = h @ self.W[i] + self.b[i]
            h = np.maximum(z, 0.0)
            preactivaciones.append(z)
            activaciones.append(h)
        salida = h @ self.W[-1] + self.b[-1]
        self._cache = (activaciones, preactivaciones)
        return salida

    def atras(self, grad: np.ndarray) -> None:
        activaciones, preactivaciones = self._cache
        g = np.asarray(grad, dtype=float)
        for i in range(len(self.W) - 1, -1, -1):
            self.gW[i][...] = activaciones[i].T @ g
            self.gb[i][...] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (preactivaciones[i - 1] > 0)

    def parametros(self):
        return self.W + self.b

    def gradientes(self):
        return self.gW + self.gb

    def copiar_de(self, otra: "Red") -> None:
        for destino, origen in zip(self.parametros(), otra.parametros()):
            destino[...] = origen

    def norma(self) -> float:
        return float(np.sqrt(sum(float(np.sum(p * p)) for p in self.parametros())))


class Adam:
    def __init__(self, parametros, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in parametros]
        self.v = [np.zeros_like(p) for p in parametros]
        self.t = 0

    def paso(self, parametros, gradientes) -> None:
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for i, (p, g) in enumerate(zip(parametros, gradientes)):
            self.m[i][...] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i][...] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            p -= self.lr * (self.m[i] / c1) / (np.sqrt(self.v[i] / c2) + self.eps)
