import gc
import logging
import torch

logger = logging.getLogger("clean-talk-backend.memory")

def clear_gpu_memory():
    """
    Actively triggers Python garbage collection and empties the PyTorch CUDA cache.
    """
    try:
        logger.info("Cleaning up memory and resetting VRAM cache...")
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            logger.info("PyTorch CUDA cache cleared successfully.")
            
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            logger.info(f"GPU VRAM Info - Allocated: {allocated:.2f}MB, Reserved: {reserved:.2f}MB")
        else:
            logger.info("CUDA not active. CPU memory garbage collection completed.")
    except Exception as e:
        logger.warning(f"Error during VRAM/RAM cleanup: {str(e)}")
