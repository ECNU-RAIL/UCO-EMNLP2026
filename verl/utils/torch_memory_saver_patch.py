"""
Patch for missing torch_memory_saver module in SGLang
"""

import sys
import types


def create_fake_torch_memory_saver():
    """Create a fake torch_memory_saver module to avoid import errors."""
    
    class FakeTorchMemorySaver:
        """Dummy TorchMemorySaver class that does nothing."""
        
        def __init__(self):
            self.enabled = False
            
        def save(self, *args, **kwargs):
            """Dummy save method."""
            pass
            
        def load(self, *args, **kwargs):
            """Dummy load method."""
            pass
            
        def clear(self, *args, **kwargs):
            """Dummy clear method."""
            pass
            
        def __getattr__(self, name):
            """Return None for any undefined attribute."""
            return lambda *args, **kwargs: None
    
    # Create the fake module
    fake_module = types.ModuleType('torch_memory_saver')
    fake_module.TorchMemorySaver = FakeTorchMemorySaver
    fake_module.__file__ = '<fake_torch_memory_saver>'
    
    return fake_module


def patch_torch_memory_saver():
    """Install the fake torch_memory_saver module if not already present."""
    if 'torch_memory_saver' not in sys.modules:
        sys.modules['torch_memory_saver'] = create_fake_torch_memory_saver()
        print("[Memory Saver Patch] Installed fake torch_memory_saver module")
