"""Serve one TextWorld game over a private stdin/stdout pipe."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, TextIO


if TYPE_CHECKING:
    from alfworld_agent.env import Game


def _write_view(game: Game, output: TextIO) -> None:
    view = game.view()
    print(
        json.dumps(
            {
                "goal": view.goal,
                "observation": view.observation,
                "admissible_commands": view.admissible_commands,
                "step_limit": view.step_limit,
                "won": game.won,
            }
        ),
        file=output,
        flush=True,
    )


def main() -> None:
    output = sys.stdout
    # Keep any TextWorld output out of the state protocol, including on import.
    with redirect_stdout(sys.stderr):
        from alfworld_agent.env import EnvError, Game

        try:
            game = Game(Path(sys.argv[1]))
            try:
                _write_view(game, output)
                for line in sys.stdin:
                    game.step(json.loads(line))
                    _write_view(game, output)
            finally:
                game.close()
        except EnvError as exc:
            print(json.dumps({"error": str(exc)}), file=output, flush=True)


if __name__ == "__main__":
    main()
