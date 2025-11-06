import torch
import pathlib
import os

# Create a patched version of torch.load
original_torch_load = torch.load

def patched_torch_load(*args, **kwargs):
    """Patched version of torch.load that handles PosixPath on Windows"""
    # Create a custom unpickler
    class PathFixingUnpickler(torch._utils._unpickler.Unpickler):
        def find_class(self, module, name):
            if module == 'pathlib' and name == 'PosixPath':
                return pathlib.WindowsPath if os.name == 'nt' else pathlib.PosixPath
            return super().find_class(module, name)
    
    # If the first argument is a file-like object, use our custom unpickler
    if len(args) > 0 and hasattr(args[0], 'read'):
        kwargs['pickle_module'] = torch._utils._python_pickle
        kwargs['pickle_load_args'] = {'Unpickler': PathFixingUnpickler}
    
    # Call the original function with our modifications
    return original_torch_load(*args, **kwargs)

# Replace torch.load with our patched version
torch.load = patched_torch_load