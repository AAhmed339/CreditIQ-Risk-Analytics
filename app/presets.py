"""Example applicant profiles for the risk scorer (illustrative, not real clients)."""

PRESETS = {
    "preset_good": dict(limit=200_000, education=1, status=[-1] * 6,
                        bill=[12_000, 9_500, 15_000, 8_000, 11_000, 7_500],
                        pay=[9_500, 15_000, 8_000, 11_000, 7_500, 10_000]),
    "preset_revolver": dict(limit=80_000, education=2, status=[0] * 6,
                            bill=[62_000, 60_500, 58_000, 55_500, 52_000, 50_000],
                            pay=[2_200, 2_100, 2_000, 2_000, 1_900, 1_800]),
    "preset_late": dict(limit=50_000, education=3, status=[2, 2, 0, 0, 0, 0],
                        bill=[48_500, 47_000, 46_200, 44_000, 41_500, 40_000],
                        pay=[0, 0, 1_600, 1_800, 1_500, 1_700]),
}
