"""`python -m bouzyges.snomedctl` is the `snomedctl` command."""

import sys

from .cli import main

sys.exit(main())
