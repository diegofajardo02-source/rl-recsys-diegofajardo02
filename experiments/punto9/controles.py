"""Los seis puntos de control de la sección 9, ejecutables.

    python controles.py          # los seis (el 6 tarda ~1 min)
    python controles.py 1 2 3    # solo los que se pidan

Cada control imprime OK o FALLA, y si falla dice dónde mirar.
La regla del enunciado: si un control falla, el error está en lo que se acaba
de escribir, no en las cien líneas anteriores.
"""

from __future__ import annotations

import sys

import numpy as np

from mi_dqn import (ORIGEN, GridWorld, Memoria, Red, calcular_objetivo,
                    caracteristicas_posicion, dqn, gradiente_una_accion,
                    hacer_mundo)

VERDE, ROJO, GRIS, FIN = "\033[32m", "\033[31m", "\033[90m", "\033[0m"
_fallos = 0


def _check(ok: bool, titulo: str, detalle: str, si_falla: str) -> None:
    global _fallos
    marca = f"{VERDE}OK   {FIN}" if ok else f"{ROJO}FALLA{FIN}"
    print(f"  {marca} {titulo}")
    print(f"        {GRIS}{detalle}{FIN}")
    if not ok:
        _fallos += 1
        print(f"        {ROJO}si falla: {si_falla}{FIN}")


def _mundo():
    # Mismos parámetros que experiments/profundo.py: rejilla(), noise=0.2,
    # step_reward=-0.04, y phi = caracteristicas_posicion(env).
    return hacer_mundo()


# ── 1 · Memoria: guardar y __len__ ────────────────────────────────────────────

def control_1() -> None:
    print("\n1 · Memoria · guardar y __len__")
    d = 4
    mem = Memoria(capacidad=5, n_caracteristicas=d)

    for i in range(3):
        mem.guardar(np.full(d, i, dtype=float), i % 4, float(i),
                    np.full(d, i + 1, dtype=float), False)
    tras_tres = len(mem)

    for i in range(3, 12):                      # se pasa de la capacidad
        mem.guardar(np.full(d, i, dtype=float), i % 4, float(i),
                    np.full(d, i + 1, dtype=float), False)
    tras_llenar = len(mem)

    _check(tras_tres == 3 and tras_llenar == 5,
           "tras 3 transiciones len=3; tras pasarse, len=capacidad y no más",
           f"len tras 3 = {tras_tres}   len tras 12 (capacidad 5) = {tras_llenar}",
           "falta el módulo en _i, o __len__ devuelve siempre capacidad")

    # extra: el reemplazo es circular, la más vieja se pisó
    _check(mem.r[0] == 10.0,
           "el reemplazo pisa lo más viejo (posición 0 = transición 10)",
           f"mem.r = {mem.r}",
           "_i no está dando la vuelta con `% capacidad`")


# ── 2 · Memoria.lote ──────────────────────────────────────────────────────────

def control_2() -> None:
    print("\n2 · Memoria.lote · cinco arreglos, un solo idx")
    d = 4
    mem = Memoria(capacidad=50, n_caracteristicas=d)
    for i in range(50):
        # marca reconocible: todo lleva el número i dentro
        mem.guardar(np.full(d, i, dtype=float), i % 4, float(i),
                    np.full(d, i + 100, dtype=float), bool(i % 2))

    rng = np.random.default_rng(0)
    bs, ba, br, bs2, bfin = mem.lote(8, rng)

    formas = (bs.shape[0], ba.shape[0], br.shape[0], bs2.shape[0], bfin.shape[0])
    _check(all(n == 8 for n in formas) and bs.shape == (8, d) and bs2.shape == (8, d),
           "un lote de 8 devuelve cinco arreglos con la misma primera dimensión, 8",
           f"formas = {bs.shape}, {ba.shape}, {br.shape}, {bs2.shape}, {bfin.shape}",
           "está indexando los cinco con índices distintos")

    coherente = (np.all(bs[:, 0] == br)
                 and np.all(bs2[:, 0] == br + 100)
                 and np.all(ba == (br.astype(int) % 4)))
    _check(bool(coherente),
           "las cinco piezas de cada transición siguen juntas",
           f"br = {br.astype(int)}   ba = {ba}   bs[:,0] = {bs[:, 0].astype(int)}",
           "cinco idx distintos: el lote sería basura coherente, no daría error "
           "y no aprendería nada")


# ── 3 · La red y la política ──────────────────────────────────────────────────

def control_3() -> None:
    print("\n3 · La red y la política · dimensiones")
    env, phi = _mundo()
    d = phi(0).size
    red = Red((d, 64, env.n_actions), seed=0)

    q0 = red.adelante(phi(0))[0]
    tabla = red.adelante(np.stack([phi(s) for s in range(env.n_states)]))
    politica = tabla.argmax(axis=1)

    _check(q0.shape == (4,),
           "red.adelante(phi(0)) devuelve 4 números (uno por acción)",
           f"phi(0) = {np.round(phi(0), 4)}   Q(s0,·) = {np.round(q0, 4)}",
           f"se equivocó en las dimensiones: son ({d}, 64, {env.n_actions})")

    _check(tabla.shape == (env.n_states, env.n_actions) and politica.shape == (20,),
           "tabla_q es una matriz 20 x 4 y la política un vector de 20 números",
           f"tabla_q {tabla.shape}   politica {politica.shape}",
           f"se equivocó en las dimensiones: son ({d}, 64, {env.n_actions})")

    _check(q0.ndim == 1,
           "la red devuelve un valor por acción, NO una acción",
           "la acción la elige el argmax, que está fuera de la red",
           "confundió Q(s,·) con la política")


# ── 4 · El objetivo ───────────────────────────────────────────────────────────

def control_4() -> None:
    print("\n4 · El objetivo · y = r + gamma·maxQ·1[no terminó]")
    env, phi = _mundo()
    d = phi(0).size
    red = Red((d, 64, env.n_actions), seed=0)
    gamma = 0.9

    br = np.array([1.0, -0.04])
    bs2 = np.stack([phi(19), phi(10)])
    bfin = np.array([True, False])                 # la primera es terminal

    objetivos = calcular_objetivo(br, bs2, bfin, red, gamma)
    maxq = red.adelante(bs2).max(axis=1)

    _check(np.isclose(objetivos[0], br[0]),
           "con una transición terminal, el objetivo es exactamente r",
           f"y[terminal] = {objetivos[0]:+.4f}   r = {br[0]:+.4f}   "
           f"(maxQ del siguiente era {maxq[0]:+.4f}, y se apagó)",
           "se le olvidó (~bfin), o lo puso al revés")

    esperado = br[1] + gamma * maxq[1]
    _check(np.isclose(objetivos[1], esperado),
           "con una transición no terminal, el término del futuro sí entra",
           f"y = {br[1]:+.4f} + {gamma}·{maxq[1]:+.4f} = {objetivos[1]:+.4f}",
           "revise el orden de r, gamma y el max")


# ── 5 · El gradiente ──────────────────────────────────────────────────────────

def control_5() -> None:
    print("\n5 · El gradiente · una sola entrada distinta de cero por fila")
    rng = np.random.default_rng(0)
    q = rng.normal(size=(32, 4))
    ba = rng.integers(0, 4, size=32)
    objetivos = rng.normal(size=32)

    grad = gradiente_una_accion(q, ba, objetivos)
    no_ceros = (grad != 0.0).sum(axis=1)

    _check(grad.shape == q.shape and np.all(no_ceros <= 1),
           "grad tiene una sola entrada distinta de cero por fila",
           f"entradas no nulas por fila: mín {no_ceros.min()}, máx {no_ceros.max()}",
           "está corrigiendo las cuatro acciones con la misma transición")

    filas = np.arange(32)
    esperado = 2.0 * (q[filas, ba] - objetivos) / 32
    _check(np.allclose(grad[filas, ba], esperado),
           "el valor es 2·(predicción − objetivo)/len(lote)",
           "derivada de L = (Q(s,a) − y)² promediada sobre el lote",
           "le falta el 2, o el /len(ba), o cambió el signo")


# ── 6 · El bucle entero ───────────────────────────────────────────────────────

def control_6(episodes: int = 300) -> None:
    print(f"\n6 · El bucle entero · {episodes} episodios (este es el que tarda)")
    env, phi = _mundo()
    ent = dqn(env, phi, episodes=episodes, gamma=0.9, seed=0)

    medio = float(np.mean(ent.retornos[-100:]))
    norma = float(ent.normas[-1])

    _check(medio > 0.0,
           "el retorno medio de los últimos 100 episodios es positivo",
           f"retorno medio = {medio:+.4f}",
           "si el retorno se queda clavado en el mínimo, el agente no llega "
           "nunca: mire el paso 4 (¿guarda term o trunc?)")

    _check(1.0 <= norma < 1000.0 and not ent.diverge,
           "‖w‖ final está en el orden de la decena, no en notación científica",
           f"‖w‖ = {norma:,.1f}   (inicial {ent.normas[0]:,.1f})   "
           f"diverge = {ent.diverge}",
           "si ve notación científica, pare de leer y vuelva al paso 4")

    print(f"\n        {ent}")


CONTROLES = {1: control_1, 2: control_2, 3: control_3,
             4: control_4, 5: control_5, 6: control_6}


if __name__ == "__main__":
    pedidos = [int(x) for x in sys.argv[1:]] or sorted(CONTROLES)
    print(f"piezas importadas desde: {ORIGEN}")
    for n in pedidos:
        CONTROLES[n]()
    print(f"\n{'=' * 70}")
    if _fallos:
        print(f"{ROJO}{_fallos} comprobación(es) fallaron{FIN}")
        sys.exit(1)
    print(f"{VERDE}todas las comprobaciones pasaron{FIN}")
