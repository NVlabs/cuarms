# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""A cuRobo World for cuArms: robots, collision objects, and kinematic queries.

`cuarms.api` builds Worlds from a Scene; applications subclass `world.World` for their own
needs. The planner core takes a World as a duck-typed argument and never imports this package.
"""
