# Copyright 2024 PRIME team and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from .registry import get_reward_manager_cls, register

__all__ = [
    "BatchRewardManager",
    "DAPORewardManager",
    "NaiveRewardManager",
    "PrimeRewardManager",
    "TeacherStudentRewardManager",
    "get_reward_manager_cls",
    "register",
]


def __getattr__(name):
    modules = {
        "BatchRewardManager": ".batch",
        "DAPORewardManager": ".dapo",
        "NaiveRewardManager": ".naive",
        "PrimeRewardManager": ".prime",
        "TeacherStudentRewardManager": ".teacher_student",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(modules[name], __name__), name)
