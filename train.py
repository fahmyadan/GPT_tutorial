from pytorch_lightning import Trainer
import torch 
from shakespeare_datasets import ShakespeareData
from model import DummyModel
from model_wrapper import  GPT
from omegaconf import DictConfig
import hydra 
from pytorch_lightning.loggers import TensorBoardLogger
from datetime import datetime

@hydra.main(config_path="configs/", config_name="train.yaml")
def main(cfg: DictConfig):
    # seq_length = 32
    # cfg = {}

    # datamod = ShakespeareData(16, seq_length)
    datamod = hydra.utils.instantiate(cfg.data)
    now = datetime.now().strftime( "%H:%M_%d/%m")
    logger = TensorBoardLogger("tb_logs", name=f"GPT_exp_{now}")

    # model = DummyModel(cfg.data.seq_len)
    model = hydra.utils.instantiate(cfg.model)
    model_wrapper = GPT(model, cfg.model_wrapper.config)

    trainer = Trainer(accelerator="gpu", max_epochs=100, logger=logger)

    trainer.fit(model_wrapper,datamodule=datamod)


    pass

if __name__ =="__main__": 
    main()
    
    
