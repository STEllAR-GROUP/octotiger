# SILO checkpoint regression tests

Configure Octo-Tiger with tests enabled. The distributed case also needs
HPX TCP and its `hpxrun.py` launcher on a non-Windows host.
Build the application and the native SILO checker, then run the suite.

```sh
cmake --build build --target octotiger silo_restart_check
ctest --test-dir build -R 'silo_restart[.]' --output-on-failure
```

Each test uses a private directory. The checker follows the master's group
references and matches blocks by name so that locality and file order can change.

| Case | Check |
| --- | --- |
| radiation | Preserve energy and all three fluxes on rewrite and after further evolution. Prolong radiation when refining a restart at time zero. |
| wd | Compare the physical star with and without radiation. Repeat each through a restart, checking the unit scales and EOS constants. Seed a nonequilibrium radiation state to catch reinitialization. |
| paths | Read a master from a different directory while identically named files with different values exist locally. |
| phase | Compare four steps under entropy driving with two steps followed by a two-step restart. Check the accumulated phase in radians. |
| root | Read and rewrite one unrefined block. |
| distributed | Write with an idle worker, then redistribute a radiation checkpoint from one locality to two and back. Verify the saved locality count in both two-process cases. |
| dimensions | Reject both smaller and larger SILO blocks before copying field data. |
| groups | Reject zero and invalid negative group counts before writing a master. |
| output | Resolve a directory without a trailing slash, check zone counts on three successive writes and propagate a failed group write. |

The writer checks for exactly one block entry per current leaf on every
snapshot. It reuses the group indices for zone counts after creating the paths.
The repeated-output test exercises this size check and reads the counts back
from SILO. It does not depend on process memory measurements.

Version 113 stores `rotation_phase` separately from the legacy time and
stores `wd_eos_a`, `wd_eos_b` and `gravity_constant` for white dwarfs.
For older files the reader derives phase from the available time and rotation
metadata and reconstructs the EOS from the saved unit scales. Older files
without gravity can lack enough information to recover the original EOS
constants exactly.
