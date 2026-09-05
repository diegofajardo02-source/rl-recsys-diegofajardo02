"""Punto 9 · «Constrúyalo usted»: dqn.py escrito otra vez, en un archivo nuevo.

No es una copia de `src/rlrs/dqn.py`: es el mismo algoritmo escrito de nuevo,
en el orden en que lo recorre la guía, y con los seis puntos de control de la
sección 9 en `controles.py`.

Orden en que se escribió (y en que conviene leerlo):

    1. Memoria.guardar / __len__      -> control 1
    2. Memoria.lote                   -> control 2
    3. Entrenamiento (red y política) -> control 3
    4. el objetivo  y = r + g·maxQ    -> control 4
    5. el gradiente de una sola acción-> control 5
    6. el bucle entero                -> control 6

Las dos muletas viven en los pasos 5 (memoria) y 8 (red objetivo) del flujo,
y las dos se apagan con un booleano.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

try:                                     # el repositorio del curso
    from rlrs.aprox import Caracteristicas, caracteristicas_posicion
    from rlrs.envs import GridWorld
    from rlrs.redes import Adam, Red
    ORIGEN = "rlrs"
except ImportError:                      # respaldo para poder ejecutar sin el repo
    from respaldo import Adam, GridWorld, Red, caracteristicas_posicion
    from typing import Callable
    Caracteristicas = Callable[[int], np.ndarray]
    ORIGEN = "respaldo"


# Ojo: `Caracteristicas` es un ALIAS DE TIPO (`Callable[[int], np.ndarray]`),
# no una clase. El vector de un estado se construye con la fábrica
# `caracteristicas_posicion(env)`, que devuelve la función phi.

def hacer_mundo(**kw):
    """El entorno y la phi del curso, con los parámetros de experiments/profundo.py."""
    env = GridWorld(noise=0.2, step_reward=-0.04, **kw)
    return env, caracteristicas_posicion(env)


# ══════════════════════════════════════════════════════════════════════════════
# 1 · Memoria  ·  cinco arreglos paralelos y un índice que da la vuelta
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Memoria:
    """Almacén circular de transiciones (x, a, r, x2, fin).

    Cinco arreglos paralelos, no una lista de objetos: así un lote sale de UNA
    indexación de NumPy y no de un bucle de Python.
    """

    capacidad: int
    n_caracteristicas: int

    def __post_init__(self) -> None:
        n, d = self.capacidad, self.n_caracteristicas
        self.s = np.zeros((n, d), dtype=float)   # estado, ya pasado por phi
        self.a = np.zeros(n, dtype=int)          # acción tomada
        self.r = np.zeros(n, dtype=float)        # recompensa recibida
        self.s2 = np.zeros((n, d), dtype=float)  # estado siguiente
        self.fin = np.zeros(n, dtype=bool)       # ¿terminó de verdad?
        self._i = 0                              # dónde escribe la próxima
        self._llena = False                      # ¿ya dio una vuelta completa?

    def __len__(self) -> int:
        # Mientras no se llene, solo son válidas las _i primeras posiciones.
        # Si esto devolviera siempre `capacidad`, el lote muestrearía ceros.
        return self.capacidad if self._llena else self._i

    def guardar(self, s, a, r, s2, fin) -> None:
        i = self._i
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s2[i] = s2
        self.fin[i] = fin
        self._i = (i + 1) % self.capacidad     # ← el módulo: cinta que se rebobina
        if self._i == 0:
            self._llena = True

    def lote(self, n: int, rng: np.random.Generator):
        # UN solo vector de índices para los cinco arreglos: si fueran cinco
        # índices distintos el lote sería basura coherente (no da error y no
        # aprende nada).
        idx = rng.integers(0, len(self), size=n)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.fin[idx]


# ══════════════════════════════════════════════════════════════════════════════
# 2 · Entrenamiento  ·  lo que devuelve el algoritmo (no es solo una red)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Entrenamiento:
    red: Red                 # el modelo (lo obvio, lo menos interesante)
    retornos: np.ndarray     # la curva de aprendizaje
    normas: np.ndarray       # la salud de los pesos, episodio a episodio
    nombre: str              # la etiqueta, para que la tabla se pueda leer

    def q_de(self, x: np.ndarray) -> np.ndarray:
        """Los Q de UN estado ya vectorizado."""
        return self.red.adelante(x)[0]

    def tabla_q(self, env: GridWorld, phi: Caracteristicas) -> np.ndarray:
        """Los Q de TODOS los estados: matriz n_states x n_actions."""
        X = np.stack([phi(s) for s in range(env.n_states)])
        return self.red.adelante(X)

    def politica(self, env: GridWorld, phi: Caracteristicas) -> np.ndarray:
        """La mejor acción en cada estado. El argmax está FUERA de la red."""
        return self.tabla_q(env, phi).argmax(axis=1)

    @property
    def diverge(self) -> bool:
        """Umbral escrito, grosero a propósito: 20x la norma inicial."""
        ultima, primera = self.normas[-1], self.normas[0]
        return bool(not np.isfinite(ultima) or ultima > 20.0 * primera)

    def __str__(self) -> str:
        estado = "DIVERGE" if self.diverge else "estable"
        medio = float(np.mean(self.retornos[-100:]))
        return (f"{self.nombre:<28s} {estado:>8s}   "
                f"retorno final {medio:+.4f}   ‖w‖ {self.normas[-1]:,.1f}")


# ══════════════════════════════════════════════════════════════════════════════
# 3 · Las piezas sueltas del paso de aprendizaje
#     (separadas para poder probarlas una a una en los controles 4 y 5)
# ══════════════════════════════════════════════════════════════════════════════

def calcular_objetivo(br, bs2, bfin, red_objetivo: Red, gamma: float) -> np.ndarray:
    """y = r + gamma * max_a' Q(s', a') * 1[no terminó].

    El `(~bfin)` va como multiplicación y no como `if` porque son 32
    transiciones a la vez y unas terminaron y otras no.
    """
    q_siguiente = red_objetivo.adelante(bs2).max(axis=1)
    return br + gamma * q_siguiente * (~bfin)


def gradiente_una_accion(q: np.ndarray, ba: np.ndarray,
                         objetivos: np.ndarray) -> np.ndarray:
    """Derivada de L = (Q(s,a) - y)^2, solo en la columna de la acción tomada.

    Las otras tres salidas no reciben gradiente: de ellas la transición
    observada no dice absolutamente nada.
    """
    filas = np.arange(len(ba))
    grad = np.zeros_like(q)
    grad[filas, ba] = 2.0 * (q[filas, ba] - objetivos) / len(ba)
    return grad


# ══════════════════════════════════════════════════════════════════════════════
# 4 · dqn()  ·  el bucle
# ══════════════════════════════════════════════════════════════════════════════

def dqn(
    env: GridWorld,
    phi: Caracteristicas,
    episodes: int = 600,
    gamma: float = 0.99,
    lr: float = 1e-3,
    oculta: int = 64,
    epsilon: float = 0.3,
    epsilon_final: float = 0.05,
    memoria: int = 5000,
    lote: int = 32,
    refresco_objetivo: int = 200,
    usar_memoria: bool = True,        # ← interruptor 1
    usar_red_objetivo: bool = True,   # ← interruptor 2
    seed: int = 0,
    nombre: str | None = None,
) -> Entrenamiento:
    """Q-learning con una red en lugar de una tabla.

    Ojo con los valores por defecto: el curso llama con episodes=300 y
    gamma=0.9. Llamar `dqn(env, phi)` a secas da otro número.
    """
    rng = np.random.default_rng(seed)
    d = phi(0).size

    red = Red((d, oculta, env.n_actions), seed=seed)
    objetivo = Red((d, oculta, env.n_actions), seed=seed)
    objetivo.copiar_de(red)                       # empiezan idénticas
    opt = Adam(red.parametros(), lr=lr)
    mem = Memoria(memoria, d)

    retornos = np.empty(episodes, dtype=float)
    normas = np.empty(episodes, dtype=float)
    pasos = 0

    for ep in range(episodes):
        # exploración: interpolación lineal de epsilon a epsilon_final
        frac = ep / max(1, episodes - 1)
        eps = epsilon + frac * (epsilon_final - epsilon)

        # 1 · reiniciar y traducir el estado
        s, _ = env.reset(seed=int(rng.integers(2 ** 31)))
        x = phi(s)
        total = 0.0

        while True:
            # 2 · elegir acción · epsilon-ávida
            if rng.random() < eps:
                a = int(rng.integers(env.n_actions))
            else:
                q_x = red.adelante(x)[0]
                a = int(rng.choice(np.flatnonzero(q_x == q_x.max())))  # empate al azar

            # 3 · actuar
            s2, r, term, trunc, _ = env.step(a)
            x2 = phi(s2)
            total += r

            # 4 · guardar (term, no trunc: un episodio cortado por el reloj sí
            #     tiene futuro)
            mem.guardar(x, a, r, x2, term)
            pasos += 1

            # 5 · de dónde sale el lote  ← MULETA 1
            if usar_memoria:
                if len(mem) >= lote:
                    bs, ba, br, bs2, bfin = mem.lote(lote, rng)
                else:
                    bs = ba = None                       # todavía no hay suficientes
            else:
                bs = x[None, :]                          # lote de tamaño 1
                ba = np.array([a])
                br = np.array([r])
                bs2 = x2[None, :]
                bfin = np.array([term])

            if bs is not None:
                # 6 · el objetivo  ← MULETA 2 (con qué red se calcula el max)
                red_objetivo = objetivo if usar_red_objetivo else red
                objetivos = calcular_objetivo(br, bs2, bfin, red_objetivo, gamma)

                # 7 · un paso de gradiente sobre la acción tomada
                q = red.adelante(bs)
                grad = gradiente_una_accion(q, ba, objetivos)
                red.atras(grad)
                opt.paso(red.parametros(), red.gradientes())

            # 8 · refrescar la fotocopia
            if usar_red_objetivo and pasos % refresco_objetivo == 0:
                objetivo.copiar_de(red)

            x = x2
            if term or trunc:
                break

        retornos[ep] = total
        normas[ep] = red.norma()

    if nombre is None:
        nombre = " · ".join([
            "con memoria" if usar_memoria else "SIN memoria",
            "con red objetivo" if usar_red_objetivo else "SIN red objetivo",
        ])
    return Entrenamiento(red=red, retornos=retornos, normas=normas, nombre=nombre)


# ══════════════════════════════════════════════════════════════════════════════
# 5 · la ablación (sección 10) · cuatro configuraciones, entorno nuevo cada vez
# ══════════════════════════════════════════════════════════════════════════════

def ablacion_dqn(
    env_fabrica: Callable[[], GridWorld],
    phi_fabrica: Callable[[GridWorld], Caracteristicas],
    episodes: int = 300,
    seed: int = 0,
    **kw,
) -> list[Entrenamiento]:
    combinaciones = [
        (True, True, "DQN completo"),
        (True, False, "sin red objetivo"),
        (False, True, "sin memoria"),
        (False, False, "sin ninguna de las dos"),
    ]
    salida = []
    for con_memoria, con_objetivo, etiqueta in combinaciones:
        env = env_fabrica()                     # entorno nuevo: comparación justa
        salida.append(
            dqn(env, phi_fabrica(env), episodes=episodes, seed=seed,
                usar_memoria=con_memoria, usar_red_objetivo=con_objetivo,
                nombre=etiqueta, **kw)
        )
    return salida
