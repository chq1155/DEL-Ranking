
import pytorch_lightning as pl
from datamodules import DataModule
from pyro_models import PyroModel
import os
import wandb
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

# DataModule Configuration for 2hkf
datamodule = DataModule(batch_size=64,
                        test_batch_size=64, 
                        poses=9, 
                        splits_fname="/path/to/project/splits.npz",
                        dataset_csv_fname='/path/to/data/dataset.csv',
                        df_eval_fname='/path/to/data/evaluation_data.csv',
                        source_eval='some_eval_source',
                        cnn_feats_train_fname='/path/to/features/cnn_feats_train.pt',
                        cnn_feats_eval_fname='/path/to/features/cnn_feats_eval.pt',
                        source_data='some_data_source',)

v_name = 'ranking_del_dock_2hkf'
exp_name = 'ranking_del_2hkf'

exp_seed = 72329

config_dict = {
    "num_particles": 1,
    "ndcg_at_k": 48,
    "listmle_weight": 1e-08,
    "lambda_w": 100000000.0,
    "act_w": 1,
    "temperature": 0.8,
    "lambda_contrast": 1e-3,
    "margin": 1e-3,
}

pl.seed_everything(exp_seed)
model = PyroModel(
                 config_dict=config_dict,
                 hidden_dim=128,
                 poses=datamodule.poses,
                 final_act='exp',
                 learning_rate=1e-04,
                 weight_decay=0.0, 
                 use_smiles=2048,
                 pose_reduce='attn_gated',
                 use_cnn_feats=224,
                 clip_norm=0.1,
                 lrd_num_steps=1250,
                 lrd_gamma=0.1,
                 n_layers=2, 
                 dropout=0.5)


logger = pl.loggers.WandbLogger(log_model="all", name=v_name, project=exp_name)
logger.watch(model, log="all")


checkpoint_callback = pl.callbacks.ModelCheckpoint(
                        monitor="val_EMA_loss/dataloader_idx_0",
                        dirpath=exp_name + '_wandb' + '/' + v_name,
                        filename='best-{epoch:02d}-{val_loss:.2f}',
                        save_last=True)


trainer = pl.Trainer(gpus=1,
                       max_epochs=8,
                       logger=logger,
                       callbacks=[checkpoint_callback])

trainer.fit(model, datamodule)
trainer.test(model, datamodule)
trainer.validate(model, datamodule)
wandb.finish()
