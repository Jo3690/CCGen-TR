CCGen-TR is a chemically grounded generation framework coupled with transfer learning (TL) and reinforcement learning (RL) targeting multiple properties for organic luminophores.

**Description:**

- CCGen-TR encompasses three levels of features within a variational autoencoder (VAE) and progressively constructs molecules by coordinating global structural organization with fine-grained variability coupled with transfer learning and reinforcement learning.
- A dataset comprising 133,670 organic luminophores (OLs) is established as a test case for CCGen-TR.
- Against seven generative models with different representation strategies, CCGen-TR achieves the best overall performance on validity, novelty, uniqueness, and plausibility.
- Reinforcement learning is integrated for the multi-property-guided generation. Here, as an example, SubOptGraph acts as the property predictor, aiming at generating deep-blue molecules with high efficiency.
- The effectiveness and potential are validated by the rediscovery of several experimentally reported highly efficient deep-blue molecules and two novelly synthesized deep-blue moelcules with high photoluminescence quantum yields (PLQYs).
- It can be extended to the fields of other complex functional molecules/materials and updated with the development of data, predictors, modules, and so on.


**Environment requirements:**

Main environment:

Python 3.7.3

We recommend using a clean Conda environment. The relevant dependencies are listed in 'requirements.txt' as shown in the main directory. Such as:  
torch==1.10.0   
torch-cluster==1.6.0  
torch-geometric==2.2.0  
torch-scatter==2.0.9  
torch-sparse==0.6.13  
torch-spline-conv==1.2.1  
torchaudio==0.10.0  
torchvision==0.11.0  
**...**

For the settings of SubOptGraph as the optical property predictor in the RL process, please refer to https://github.com/Jo3690/SOG to get all packages prepared. We have offered the weights of the predictors for emission peaks and PLQYs here in Model_paras/.

**The pretraining of CCGen-TR:**

First, preprocess the vocabulary files to decompose the molecular graphs to get the substructures and connectivity points:

python cal_vocab.py  < data.txt > vocab.txt

Then, get the graph data, ready for the (pre)training of the model:

python data_process.py --train data.txt --vocab vocab.txt --save_dir ./data/

After that, for the (pre)training process:

python model_train.py --train ./data/ --vocab vocab.txt --save_dir ./ckpt/

**The molecular sampling:**

To get the new samples from the trained model:

python sample.py --vocab vocab.txt --model ./ckpt/model.ckpt --nsample 10000 > sampled_mols.txt

**The transfer learning of the model:**

For the generation of the complex funcational molecules on a specific domain (taking blue-emitting molecules as an example here):

python transfer_train.py --train blue_mols.txt --vocab vocab.txt --save_dir ./transfer_save/ --generative_model ./ckpt/model.ckpt

**The RL process:**

For the multi-property-guided generation, we use reinforcement learning, speficically, proximal policy optimization (PPO), to generate desired OLs (taking deep-blue molecules with high PLQY as a case):

python RL.py --vocab vocab.txt --generative_model ./transfer_save/finetune.ckpt

**We provide:**  
A checkpoint file under the path of ./ckpt/ for the weight of pretrained model.  
A checkpoint file under the path of ./transfer_save/ for the weight of the finetuned model.  
The original processed graph data under the path of ./data/.   
A vocabulary file named 'vocab.txt'.
The molecules from the RL process in rl.xlsx.    
For the evaluation metrics of the models, please see ./metrics/, where we also provide the sampled molecules from  all the models.

In addition, you can also train your own model through the data we uploaded ('data.txt', encompassing all 133,670 OLM SMILES) or do any modifications you like.



