"""A run is profiled only when `prof.enabled` is set."""

from unittest import IsolatedAsyncioTestCase, mock

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.parameters import PARAMS


class ProfilingTest(IsolatedAsyncioTestCase):
    async def test_profiling_follows_the_setting(self):
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                mock.patch.object(PARAMS.prof, "enabled", enabled),
                mock.patch.object(Bouzyges, "_run", return_value=True),
                mock.patch("cProfile.Profile") as profile,
                mock.patch("pstats.Stats"),
            ):
                bouzyges = object.__new__(Bouzyges)
                self.assertTrue(await bouzyges.run(lambda *_: None))
                self.assertEqual(profile.called, enabled)
