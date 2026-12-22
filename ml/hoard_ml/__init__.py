# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The machine-learning half of hoard: embeds images, fetches candidates
from a booru and trains the taste model. Everything it knows goes into the
SQLite database described by ../schema.sql, which the C++ app reads."""

__version__ = "0.9.4"
# What every request says it is.
USER_AGENT = f"hoard/{__version__}"
