"""La ablación de la sección 10, con varias semillas.

    uv run python experiments/punto9/ablacion.py
    uv run python experiments/punto9/ablacion.py --semillas 6
"""

from __future__ import annotations

import argparse

import numpy as np

from mi_dqn import ORIGEN, GridWorld, ablacion_dqn, caracteristicas_posicion

GAMMA = 0.9


def rejilla() -> GridWorld:
    return GridWorld(noise=0.2, step_reward=-0.04)


def ic(xs):
    """Media e intervalo del 95 %. Un promedio sin intervalo no es un resultado."""
    a = np.asarray(xs, dtype=float)
    h = 1.96 * float(a.std(ddof=1)) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return float(a.mean()), float(a.mean()) - h, float(a.mean()) + h


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--semillas", type=int, default=6)
    p.add_argument("--episodios", type=int, default=300)
    args = p.parse_args()

    print(f"piezas importadas desde: {ORIGEN}")
    print(f"\n  {args.semillas} semillas x {args.episodios} episodios\n")

    por_etiqueta: dict[str, list[float]] = {}
    for seed in range(args.semillas):
        for ent in ablacion_dqn(rejilla, caracteristicas_posicion,
                                episodes=args.episodios, gamma=GAMMA, seed=seed):
            medio = float(np.mean(ent.retornos[-100:]))
            por_etiqueta.setdefault(ent.nombre, []).append(medio)

    print(f"  {'configuración':<24s} {'media':>9s}   {'IC 95 %':>20s}   {'peor':>8s}")
    for etiqueta, xs in por_etiqueta.items():
        m, lo, hi = ic(xs)
        print(f"  {etiqueta:<24s} {m:+9.4f}   [{lo:+8.4f}, {hi:+8.4f}]   {min(xs):+8.4f}")

    print("\n  por semilla:")
    cab = "  ".join(f"S{i}" for i in range(args.semillas))
    print(f"  {'':<24s} {cab}")
    for etiqueta, xs in por_etiqueta.items():
        fila = "  ".join(f"{x:+.2f}" for x in xs)
        print(f"  {etiqueta:<24s} {fila}")

    # el propio programa se pone el freno: ¿se solapan los intervalos?
    limites = {e: ic(xs)[1:] for e, xs in por_etiqueta.items()}
    etiquetas = list(limites)
    solapan = [(a, b) for i, a in enumerate(etiquetas) for b in etiquetas[i + 1:]
               if limites[a][0] <= limites[b][1] and limites[b][0] <= limites[a][1]]
    print()
    if solapan:
        print(f"  Ojo: con {args.semillas} semillas NO se puede ordenar estos pares,")
        for a, b in solapan:
            print(f"    · «{a}» y «{b}» tienen intervalos que se solapan")
    else:
        print("  Ningún par de intervalos se solapa.")


if __name__ == "__main__":
    main()
