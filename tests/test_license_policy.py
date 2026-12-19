"""GPL y AGPL se rechazan. LGPL no entra en esa regla."""

from tv_match_analysis_tennis.license_policy import (
    is_banned_distribution,
    is_forbidden_license,
)

CASES = [
    ("MIT", False),
    ("Apache-2.0", False),
    ("BSD-3-Clause", False),
    ("GNU General Public License v3 (GPLv3)", True),
    ("GNU Affero General Public License v3", True),
    ("AGPL-3.0-only", True),
    ("Platform Model License 1.0", True),
    ("PML-1.0", True),
    ("GNU Lesser General Public License v3", False),
    ("LGPL-2.1-only", False),
    ("LGPLv3", False),
    ("MIT OR GPL-3.0-only", True),
    ("UNKNOWN", False),
    (
        "BSD License\n" + ("redistribution allowed. " * 40) + "\nGNU General Public License\n",
        False,
    ),
    ("GNU General Public License v3\n" + ("terms. " * 80), True),
]


def test_forbidden_licenses() -> None:
    for name, forbidden in CASES:
        assert is_forbidden_license(name) is forbidden, name


def test_banned_distributions() -> None:
    assert is_banned_distribution("Ultralytics")
    assert is_banned_distribution("rfdetr_plus")
    assert not is_banned_distribution("supervision")
    assert not is_banned_distribution("rfdetr")
