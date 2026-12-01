import os, subprocess

import pytorch_lightning as pl, pickle
import sys
import torch
from torch.utils.data import DistributedSampler

# horrible hack to get around this repo not being a proper python package
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.getcwd()))
sys.path.append(SCRIPT_DIR)

from read_emg import (
    EMGDataset,
    PreprocessedEMGDataset,
    PreprocessedSizeAwareSampler,
    EMGDataModule,
    ensure_folder_on_scratch,
)
from dataloaders import (
    LibrispeechDataset,
    cache_dataset,
    collate_gaddy_or_speech
)
from helpers import get_emg_pred, get_audio_pred, \
    load_model_from_id


# https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html
# not sure if makes a difference since we use fp16
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
##
def load_dataloaders(max_len=128000, togglePhones=False):

    scratch_directory = os.environ["SCRATCH"]
    gaddy_dir = os.path.join(scratch_directory, "GaddyPaper")

    data_dir = os.path.join(gaddy_dir, "processed_data/")
    normalizers_file = os.path.join(SCRIPT_DIR, "normalizers.pkl")
    # librispeech_directory = "/oak/stanford/projects/babelfish/magneto/librispeech-cache"
    librispeech_directory = os.path.join(os.environ['SCRATCH'], "librispeech-cache")
    val_bz = 8
    
    librispeech_val_cache = os.path.join(
        librispeech_directory, "2024-01-23_librispeech_noleak_val_phoneme_cache"
    )
    librispeech_test_cache = os.path.join(
        librispeech_directory, "2024-01-23_librispeech_noleak_test_phoneme_cache"
    )

    emg_datamodule = EMGDataModule(
        data_dir,
        togglePhones,
        normalizers_file,
        max_len=max_len,
        collate_fn=collate_gaddy_or_speech,
        pin_memory=True,
    )

    collate_fn = collate_gaddy_or_speech


    val_dl = torch.utils.data.DataLoader(
        emg_datamodule.val,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=0,
        batch_size=val_bz,
    )
    test_dl = torch.utils.data.DataLoader(
        emg_datamodule.test,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=0,
        batch_size=val_bz,
    )
    
    per_index_cache = True  # read each index from disk separately
    
    speech_val = cache_dataset(
        librispeech_val_cache,
        LibrispeechDataset,
        per_index_cache,
        remove_attrs_before_save=["dataset"],
    )()
    
    speech_test = cache_dataset(
        librispeech_test_cache,
        LibrispeechDataset,
        per_index_cache,
        remove_attrs_before_save=["dataset"],
    )()
    
    libri_val_dl = torch.utils.data.DataLoader(
        speech_val,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=0,
        batch_size=val_bz,
    )

    libri_test_dl = torch.utils.data.DataLoader(
        speech_test,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=0,
        batch_size=val_bz,
    )

    
    return val_dl, test_dl, libri_val_dl, libri_test_dl


max_len = None
togglePhones = None

choose = "last"
model, config, output_directory = load_model_from_id(ri, choose=choose)
if max_len != config.max_len or togglePhones != config.togglePhones:
    val_dl, test_dl, libri_val_dl, libri_test_dl = load_dataloaders(
        max_len=config.max_len, togglePhones=config.togglePhones)
    max_len = config.max_len
    togglePhones = config.togglePhones
emg_vocal_val_pred = get_emg_pred(model, val_dl, "parallel_raw_emg")
emg_vocal_test_pred = get_emg_pred(model, test_dl, "parallel_raw_emg")
emg_silent_val_pred = get_emg_pred(model, val_dl)
emg_silent_test_pred = get_emg_pred(model, test_dl)
audio_val_pred = get_audio_pred(model, val_dl)
audio_test_pred = get_audio_pred(model, test_dl)
libri_val_pred = get_audio_pred(model, libri_val_dl)
libri_test_pred = get_audio_pred(model, libri_test_dl)

predictions = {
    "emg_silent_val_pred": emg_silent_val_pred,
    "emg_silent_test_pred": emg_silent_test_pred,
    "emg_vocal_val_pred": emg_vocal_val_pred,
    "emg_vocal_test_pred": emg_vocal_test_pred,
    "audio_val_pred": audio_val_pred,
    "audio_test_pred": audio_test_pred,
    "librispeech_val_pred": libri_val_pred,
    "librispeech_test_pred": libri_test_pred,
}
path = os.path.join(output_directory, "2024-01-28_predictions.pkl")
with open(path, "wb") as f:
    pickle.dump(predictions, f)
print("finished!")

##
