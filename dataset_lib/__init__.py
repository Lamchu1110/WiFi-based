#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 21 09:03:07 2024

@author: jackson-devworks
"""

def __getattr__(name):
    if name in ("make_dataloader", "make_dataset"):
        from . import mmfi
        return getattr(mmfi, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
