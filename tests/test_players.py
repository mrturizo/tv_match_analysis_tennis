"""Selección de un jugador por lado, sin ids fijos."""

from tv_match_analysis_tennis.stages.players.select import (
    PlayerCandidate,
    select_players_by_net_side,
)


def test_selects_one_player_per_side_and_ignores_line_judge() -> None:
    far, near = select_players_by_net_side(
        [
            PlayerCandidate(track_id=7, x_m=-1.0, y_m=-8.0, samples=4),
            PlayerCandidate(track_id=12, x_m=1.5, y_m=7.0, samples=5),
            PlayerCandidate(track_id=3, x_m=8.0, y_m=6.0, samples=9),
            PlayerCandidate(track_id=4, x_m=0.2, y_m=0.0, samples=6),
            PlayerCandidate(track_id=9, x_m=3.0, y_m=-7.0, samples=2),
        ]
    )
    assert far is not None and near is not None
    assert far.track_id == 7
    assert near.track_id == 12
    assert {far.track_id, near.track_id} != {1, 2}
