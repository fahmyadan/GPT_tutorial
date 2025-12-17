# GPT2 Implementation 

This is a GPT2 implementation that aims to faithfully reproduce the original GPT2 paper based on the following references: 

- [Attention is all you need](https://arxiv.org/abs/1706.03762)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

The repo only contains code for the model and pre-training.

It is written in such a way that is intended to be as explicit as possible, paying close attention to the linear algebra and normalisation (e.g. softmax and layernorm) in the attention blocks and decoder layers. For instance, we use `nn.Parameter()` along with `torch.einsum` to reinforce the key operations instead of just `nn.Linear`. As a result, training might be slower than if you just used the highly optimized torch functions like `nn.Linear` of `torch.nn.functional.softmax`.  

Inspired by [kaparthy's nanoGPT](https://github.com/karpathy/nanoGPT), we also train on the TinyShakespeare dataset hosted on HuggingFace. 

Requirements are minimal but note that the code is tested for `torch==2.9` which requires at least `CUDA=12.6`.

```bash 
conda create -n gpt python=3.10
conda activate gpt
pip install -r requirements.txt
python3 train.py

```