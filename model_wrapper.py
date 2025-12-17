from typing import Any
import torch 
from torch import nn 
from pytorch_lightning import LightningModule
from typing_extensions import Callable, Tuple, Dict , Any 
from dataclasses import dataclass
import hydra 
from omegaconf.omegaconf import DictConfig
import einops
import os 
from pathlib import Path 
import pickle

class GPT(LightningModule):

    def __init__(self, model, config, loss_fn: Callable =None, tokenizer: Tuple[Any]=None):
        super().__init__()

        self.model = model 

        self.loss_fn = loss_fn if loss_fn else nn.CrossEntropyLoss() 
        self.cfg = config 
        self.warmup = self.cfg.lr_schedulers.linear.total_iters
        self.tokenizer = tokenizer

    def on_fit_start(self):
        """ Updates the lr_scheduler_config used by lightning to set up the optimization schedules.
            Important to ensure the order remains [linear,cosine] for this model. 

        """
        total_steps = self.trainer.estimated_stepping_batches
        warmup = self.cfg.lr_schedulers.linear.total_iters
        assert total_steps > warmup, "Total steps must exceed warmup steps"

        cosine_steps = int(total_steps - warmup)

        self.lr_schedulers()._schedulers[-1].T_max = cosine_steps 
        self.lr_schedulers()._schedulers[-1].last_epoch = -1
        

    def forward(self, x: torch.Tensor, stage:str = 'train'):

        return self.model(x)
    
    def training_step(self, batch:Tuple[torch.Tensor], batch_idx:int):
        x , y = batch 
        
        # Get y_hat
        y_hat = self(x)
        y_hat = einops.rearrange(y_hat,"b t c -> b c t")
        #compute loss 

        loss = self.loss_fn(y_hat, y)
        info = {'ce_loss': loss, "loss":loss}
        self.log_dict(info)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        return info 
    
    def validation_step(self, batch:Tuple[torch.Tensor]):

        x , y = batch 

        with torch.no_grad():
            y_hat = self(x, 'val')
            y_hat = einops.rearrange(y_hat,"b t c -> b c t")
            loss = self.loss_fn(y_hat, y)
            info = {"loss": loss, 'ce_loss': loss}
            self.log_dict(info)
            self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss , info 
    
    def on_validation_epoch_end(self):
        # --- 1. Set up initial conditions for generation ---
        
        # IMPORTANT: You need to define a starting sequence. 
        # e.g., the token ID for <start_of_text> or a short phrase.
        # For a simple example, let's use a batch size of 1 and a sequence of 1 starting token (e.g., token ID 1).
        # Ensure this tensor is on the correct device.
        device = self.device 
        
        # 🚨 NOTE: Replace 1 with your actual <BOS> token ID or a meaningful starting token. "\n": 0
        initial_idx = torch.tensor([[0]], dtype=torch.long, device=device) 
        
        max_new_tokens = 500 # How long of a sequence to generate
        num_samples = 2

        metadata_path = os.path.join(Path(__file__).parents[0], "metadata.pkl")
        with open(metadata_path, "rb") as f: 
            meta = pickle.load(f)
            decoder: Dict[int, str] = meta["itos"]
        # --- 2. Run the Generation Function ---
        
        self.eval() # Ensure model is in evaluation mode (important for dropout/batchnorm)
        with torch.no_grad():
            model_outs = [f"\n--- Epoch {self.current_epoch} Generation Sample ---"]
            for i in range(num_samples):
                generated_tokens = self.generate(
                    idx=initial_idx, 
                    max_new_tokens=max_new_tokens, 
                    temperature=0.8, # A little warmth for variety
                    top_k=40
                )
  
                generated_text = [decoder[i] for i in generated_tokens[0].tolist()]
                generated_text: str = "".join(generated_text)
                model_outs.extend(generated_text)
        generated_script = "".join(model_outs)
        
        # Log the generated text
        print(f"\n--- Epoch {self.current_epoch} Generation Sample ---")
        print(generated_script)

        output_path = os.path.join(Path(__file__).parents[0], "output.txt")
        separator = f"\n\n======================================================\n"
        generated_script = separator + generated_script + separator

        with open(output_path, "a") as f:
            f.write(generated_script)


        self.train() # Return model to training mode
        # Use PyTorch Lightning's logger to save the text
        self.logger.experiment.add_text(
            "generation_sample", 
            generated_text, 
            self.global_step
        )
        # Log the epoch-aggregated loss
        # val_loss = self.trainer.callback_metrics.get('val_loss', torch.tensor(0.0)).item()
        # print(f"Validation Loss: {val_loss:.4f}")

    def configure_optimizers(self):
        """ Applies AdamW optimizer (as per GPT2) to all parameters EXCL: 
                - bias params
                - gain params (layer normalisation)
            
            
            Returns: Optimizer, Schedulers for particular model optimization
        """

        if self.cfg.get("optimizer"): 
            l2_decay = []
            no_decay = []

            for name, params in self.model.named_parameters():
                if not params.requires_grad:
                    continue 
                if name.endswith(".bias") or "layernorm" in name.lower() or "ln" in name.lower():
                    no_decay.append(params)
                else:
                    l2_decay.append(params)

            optim_params = [{"params":no_decay, "weight_decay":0}, {"params": l2_decay}]

            # optimizer = hydra.utils.instantiate(self.cfg.optimizer, params=optim_params)
            optimizer = torch.optim.AdamW(
                                        optim_params,
                                        lr=self.cfg.optimizer.lr,
                                        weight_decay=self.cfg.optimizer.weight_decay,
                                        # betas=(0.9, 0.999),
                                        # eps=1e-8,
                                    )
        else:
            optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-4)
        
        schedulers = []
        for sch_type, args in self.cfg.lr_schedulers.items():
            if sch_type == "linear":
                sched = hydra.utils.instantiate(args, optimizer = optimizer)
            else:
                #cosine 
                sched = hydra.utils.instantiate(args, optimizer = optimizer, T_max= 1) # T_max to be updated in callback
            schedulers.append(sched)
             
        schedulers = torch.optim.lr_scheduler.SequentialLR(optimizer= optimizer, schedulers=schedulers, milestones=[self.warmup])


        return [optimizer], [{"scheduler": schedulers,
                             "interval": "step",
                             "frequency": 1,
                            }]
                
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.model.cfg.seq_len else idx[:, -self.model.cfg.seq_len :]
            # forward the model to get the logits for the index in the sequence
            logits = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = nn.functional.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx