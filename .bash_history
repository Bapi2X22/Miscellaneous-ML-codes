cd A100_test/
ls -ltrh
cd predictions_good_data/
ls -ltrh
cd checkpoints/
ls -ltrh
cd ..
ls -ltrh
cd ..
ls -ltrh
cd ..
ls -ltrh
vi Prediction_A100_MC.sh
ls -ltrh
cd pickles/A100_test/SemiParam/
ls -ltrh
cd Data_Inference/
cd MC/
ls -ltrh
cd checkpoints/
ls -ltrh
cd ..
ls -ltrh
mv pred.pickle pred_old.pickle
ls -ltrh
mv sigma_pred_tb.pickle sigma_pred_tb_old.pickle
mv params_tb.pickle params_tb_old.pickle
ls -ltrh
mv predictions_A100_MC.log predictions_A100_MC_old.log
ls -ltrh
cd checkpoints/
ls -ltrh
cd ..
ls -ltrh
cd checkpoints/
lgh
ls -ltrh
cd ..
ls -ltrh
cd predictions/
ls -ltrh
cd checkpoints/
ls -ltrh
cd ..
ls -ltrh
cd ..
ls -ltrh
cd checkpoints/
ls -ltrh
conda activate ml
python
ls -ltrh
cd ..
ls -ltrh
cd ..
ls -ltrh
mv cartfeat.pt cartfeat_last_old.pt 
ls -ltrh
mv cartfeat_MC.pt cartfeat.pt
ls -ltrh
mv trueE_target.pickle trueE_target_last_old.pickle
ls -ltrh
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_rechits_MC/trueE_target_MC.pickle .
ls -ltrh
mv trueE_target_MC.pickle trueE_target.pickle
ls -ltrh
mv /home/bbapi/pickles/A100_test/SemiParam/Data_Inference/MC/
cd /home/bbapi/pickles/A100_test/SemiParam/Data_Inference/MC/
ls -ltrh
screen -r 2166334.pts-6.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
ls -ltrh
cd pickles
ls -ltrh
vi torch_fixer.py
python torch_fixer.py
ls -ltrh
rm cartfeat.pt
mv cartfeat_fixed.pt cartfeat.pt
ls -ltrh
rm pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log 
ls -ltrh pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
ls -ltrh pickles/A100_test/SemiParam/Data_Inference/MC
ls -ltrh A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
rm A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
ls -ltrh A100_test/SemiParam/Data_Inference/MC/
screen -r 2166334.pts-6.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log 
tail -f A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
screen -r 2166334.pts-6.fortytwo
tail -f A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
screen -r 2166334.pts-6.fortytwo
rm A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log 
ls -ltrh A100_test/SemiParam/Data_Inference/MC/
vi ../Prediction_A100_MC.sh 
vi ../Prediction_A100_MC.sh
screen -r 2166334.pts-6.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log 
tail -f A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
screen -r 2166334.pts-6.fortytwo
tail -f A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
rm A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
vi ../Prediction_A100_MC.sh
screen -r 2166334.pts-6.fortytwo
tail -f A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
screen -r 2166334.pts-6.fortytwo
tail -f A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC.log
ls -ltrh
cd A100_test/SemiParam/Data_Inference/MC/
ljh
ls -ltrh
python
cd pickles/A100_test/SemiParam/Data_Inference/MC/
ls -ltrh
cd pickles/
ls -ltrh
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files/trueE_target_Data.pickle .
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files/cartfeat_Data.pickle .
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files/cartfeat_Data.pt .
ls -ltrh
vi torch_fixer.py
conda activate ml
python torch_fixer.py
ls -ltrh
mv cartfeat.pt cartfeat_MC.pt
ls -ltrh
mv cartfeat_fixed.pt cartfeat.pt
ls -ltrh
mv trueE_target.pickle trueE_target_MC.pickle
mv trueE_target_Data.pickle trueE_target.pickle
ls -ltrh
cd 
ls -ltrh
cp Prediction_A100_MC.sh Prediction_A100_Data_cleaned.sh
vi Prediction_A100_Data_cleaned.sh 
cd pickles/A100_test/SemiParam/
ls -ltrh
cd Data_Inference/
ls -ltrh
mv pred.pickle pred_oldv4.pickle
mv sigma_pred_tb.pickle sigma_pred_tb_oldv4.pickle
mv params_tb.pickle params_tb_oldv4.pickle
ls -ltrh
pwd
ls -ltrh checkpoints/
ls -ltrh MC/checkpoints/
cd 
ls -ltrh
vi Prediction_A100_Data_cleaned.sh 
screen -r 2166334.pts-6.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/predictions_A100_Data_cleaned.log 
ls -ltrh
cd pickles/A100_test/SemiParam/Data_Inference/
ls -ltrh
cd ..
ls -ltrh
cd predictions/
ls -ltrh
cd ..
ls -ltrh
cd ..
ls -ltrh
cd predictions/
ls -ltrh
cd Analysis_Notebooks/
LH
ls -ltrh
cp DRN_analysis_MC.ipynb DRN_analysis_cleaned_data.ipynb
ls -ltrh
scp -r ResponseFits_DRN_MC/* bbapi@lxplus.cern.ch:/eos/user/b/bbapi/www/ResponseFits_DRN_data/DRN_MC/
scp -r ResponseFits_DRN_Data_cleaned/* bbapi@lxplus.cern.ch:/eos/user/b/bbapi/www/ResponseFits_DRN_data/DRN_Data_cleaned/
conda activate ml_wirth_root
squeue
conda activate ml
lh
nvitop
lh
./Prediction_A100_MC.sh 
squeue
./Prediction_A100_MC.sh 
nvitop
./Prediction_A100_MC.sh 
nvitop
./Prediction_A100_MC.sh 
nvitop
lh
./Prediction_A100_Data_cleaned.sh
nvitop
pwd
tail -f pickles/A100_test/SemiParam/Data_Inference/predictions_A100_Data_cleaned.log 
lh
cd p    q
ls -ltrh
cd pickles/
ls -ltrh
mv cartfeat.pt cartfeat_MC_without_presel.pt
mv trueE_target.pickle trueE_target_MC_without_presel.pickle
ls -ltrh
cd ..
ls -ltrh
vi V
cp Prediction_A100_MC.sh Prediction_A100_MC_presel.sh
ls -ltrh
vi Prediction_A100_MC_presel.sh
ls -ltrh
srun --pty --partition=GPU-AI bash -i
screen -list
screen -r 223663.pts-1.fortytwo
ls -ltrh
vi Prediction_A100_MC_presel.sh 
cd /home/bbapi/pickles/A100_test/SemiParam/Data_Inference/MC/
ls -ltrh
mv pred.pickle pred_MC_without_presel.pickle
mv sigma_pred_tb.pickle sigma_pred_tb_MC_without_presel.pickle
mv params_tb.pickle params_tb_MC_without_presel.pickle
ls -ltrh
cd 
ls -ltrh
cd pickles/
ls -ltrh
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_MC_after_presel/cartfeat_MC_presel.pt .
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_MC_after_presel/trueE_target_MC_presel.pickle .
ls -ltrh
mv cartfeat_MC_presel.pt cartfeat_unfixed.pt
mv trueE_target_MC_presel.pickle trueE_target_unfixed.pickle
ls -ltrh
mv trueE_target_unfixed.pickle trueE_target.pickle
ls -ltrh
vi torch_fixer.py
conda activate ml
python torch_fixer.py
ls -ltrh
cd ..
ls -ltrh
vi Prediction_A100_MC_presel.sh
screen -r 223663.pts-1.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC_presel.log 
screen -r 223663.pts-1.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC_presel.log
ls -ltrh
cd pickles/A100_test/SemiParam/Data_Inference/MC/
ls -ltrh
cd ..
ls -ltrh
cd ..
cd predictions/
ls -ltrh
cd Analysis_Notebooks/
ls -ltrh
cp DRN_analysis_MC.ipynb DRN_analysis_MC_presel.ipynb
ls -ltrh
cd ../../SemiParam/Data_Inference/MC/
ls -ltrh
cd 
ls -ltrh
cd pickles/
ls -ltrh
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_DATA_after_presel/cartfeat_DATA_presel.pt .
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_DATA_after_presel/trueE_target_DATA_presel.pickle .
ls -ltrh
mv cartfeat.pt cartfeat_MC_presel.pt
mv trueE_target.pickle trueE_target_MC_presel.pickle
ls -ltrh
vi torch_fixer.py
python torch_fixer.py
ls -ltrh
mv trueE_target_DATA_presel.pickle trueE_target.pickle
ls -ltrh
pwd
cd A100_test/SemiParam/Data_Inference/
ls -ltrh
mv pred.pickle pred_without_presel.pickle
mv sigma_pred_tb.pickle sigma_pred_tb_without_presel.pickle
mv params_tb.pickle params_tb_without_presel.pickle
ls -ltrh
pwd
cd 
ls -ltrh
cp Prediction_A100_Data_cleaned.sh Prediction_A100_Data_presel.sh
vi Prediction_A100_Data_presel.sh
screen -r 223663.pts-1.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/predictions_A100_Data_presel.log
screen -r 223663.pts-1.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/predictions_A100_Data_presel.log
cd pickles/A100_test/SemiParam/Data_Inference/
ls -ltrh
lh
cd pickles/A100_test/
ls -ltrh
cd predictions/Analysis_Notebooks/
ls -ltrh
cp DRN_analysis_cleaned_data.ipynb DRN_analysis_DATA_presel.ipynb
ls -ltrh
cd ..
cd SemiParam/Data_Inference/
ls -ltrh
cd 
ls -ltrh
vi Prediction_A100_Data_presel.sh
cd pickles/
ls -ltrh
cd A100_test/
ls -ltrh
cd predictions/
ls -ltrh
vi checkpoints
ls -ltrh checkpoints/
ls -ltrh ../SemiParam/Data_Inference/MC/checkpoints/
cd 
cd pickles/
ls -ltrh
mkdir pt_files
ls -ltrh
mv cartfeat*.pt pt_files/
ls -ltrh
mkdir trueE_files
mv trueE_target*.pickle trueE_files/
ls -ltrh
ls -ltrh trueE_files/
ls -ltrh pt_files/
ls -ltrh
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_DATA_after_presel/cartfeat_DATA_presel.pt .
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_DATA_after_presel/trueE_target_DATA_presel.pickle .
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_MC_after_presel/trueE_target_MC_presel.pickle .
lh
cd pickles/A100_test/SemiParam/Data_Inference/MC/
ls -ltrh
mkdir pred_dir
ls -ltrh
mv pred*.pickel pred_dir/
mv pred*.pickle pred_dir/
ls -ltrh
mv params_tb*.pickle pred_dir/
ls -ltrh
mv sigma_pred_tb*.pickle pred_dir/
ls -ltrh
cd ..
ls -ltrh
cd ..
ls -ltrh
cd Data_Inference/
ls -ltrh
mkdir pred_dir
ls -ltrh
mv sigma_pred_tb*.pickle pred_dir/
mv params_tb*.pickle pred_dir/
mv pred*.pickle pred_dir/
ls -ltrh
cd 
ls -ltrh
vi Prediction_A100_Data_presel.sh
cd pickles/
ls -ltrh
vi torch_fixer.py
conda activate ml
ls -ltrh
python torch_fixer.py
ls -ltrh
mv trueE_target_DATA_presel.pickle trueE_target.pickle
ls -ltrh
cd ..
vi Prediction_A100_Data_presel.sh
screen -r 2166334.pts-6.fortytwo
screen -list
scp bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/processed_files_MC_after_presel/cartfeat_MC_presel.pt .
screen -r 223663.pts-1.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/predictions_A100_Data_presel.log
ls -ltrh
cd pickles/A100_test/SemiParam/Data_Inference/
ls -ltrh
vi predictions_A100_Data_presel.log
ls -ltrh pred_dir/
ls -ltrh
cd 
ls -ltrh
screen -r 223663.pts-1.fortytwo
ls -ltrh
cd pickles/
ls -ltrh
mv cartfeat.pt cartfeat_DATA_old.pt
mv trueE_target.pickle trueE_target_v2.pickle
ls -ltrh
vi torch_fixer.py
conda activate ml
python torch_fixer.py
ls -ltrh
mv trueE_target_MC_presel.pickle trueE_target.pickle
ls -ltrh
cd ..
ls -ltrh
screen -r 223663.pts-1.fortytwo
tail -f pickles/A100_test/SemiParam/Data_Inference/predictions_A100_Data_presel.log 
ls -ltrh
ls -ltrh
cd A100_test/SemiParam/
ls -ltrh
cd Data_Inference/
ls -ltrh
cd ..
ls -ltrh
cd ../predictions/Analysis_Notebooks/
ls -ltrh
cp DRN_analysis_DATA_presel.ipynb DRN_analysis_DATA_presel_v2.ipynb
ls -ltrh
cd 
ls -ltrh
cd pickles/
ls -ltrh
cd A100_test/SemiParam/Data_Inference/MC/
ls -ltrh
cd ..
ls -ltrh
cd ..
cd predictions/Analysis_Notebooks/
ls -ltrh
cp DRN_analysis_MC_presel.ipynb DRN_analysis_MC_presel_v2.ipynb
tail -f pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC_presel.log 
cd pickles/A100_test/SemiParam/Data_Inference/MC/
ls -ltrh
cd 
ls -ltrh
cd pickles/
ls -ltrh
cd 
ls -ltrh
vi Prediction_A100_Data_presel.sh
cd DRN_AtoGG/
ls -ltrh
vi train 
pwd
ls -ltrh
pwd
scp hgcal_electron_data_large.h5 bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/
ls -ltrh
scp 'hgcal_electron_data_large.h5.gz?download=1' bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/
ls -ltrh
mv hgcal_electron_data_large.h5 hgcal_electron_data_large_old.h5
ls -ltrh
gunzip 'hgcal_electron_data_large.h5.gz?download=1'
mv 'hgcal_electron_data_large.h5.gz?download=1' hgcal_electron_data_large.h5.gz
ls -ltrh
gunzip hgcal_electron_data_large.h5.gz
head hgcal_electron_data_large.h5.gz
h5ls hgcal_electron_data_large.h5.gz
module load hdf5
h5ls hgcal_electron_data_large.h5.gz
file h5ls hgcal_electron_data_large.h5.gz
scp hgcal_electron_data_large_old.h5 bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/
ls -ltrh
cd pickles/
ls -ltrh
cd A100_test/
ls -ltrh
cd ..
ls -ltrh
cd ..
ls -ltrh
cd pickles/
ls -ltrh
cd pt_files/
ls -ltrh
conda activate ml
ls -ltrh
tail -f pickles/A100_test/SemiParam/Data_Inference/MC/predictions_A100_MC_presel.log 
ls -ltrh
cd pickles/
ls -ltrh
cd trueE_files/
ls -ltrh
python 
ls -ltrh
python
cd ..
ls -ltrh
cd pt_files/
ls -ltrh
scp cartfeat_train.pt bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/
ls -ltrh
cd ..
ls -ltrh
cd A100_test/predictions/
cd Analysis_Notebooks/
ls -ltrh
touch Layer_energy_dist.ipynb
cd 
cd pickles/pt_files
ls -ltrh
pwd
ls -ltrh
scp /home/bbapi/pickles/A100_test/predictions/Analysis_Notebooks/Layer_energy_dist.ipynb bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/
cd ..
cd trueE_files/
ls -ltrh
scp trueE_target_train.pickle bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/
cd ..
ls -ltrh
cd A100_test/predictions/Analysis_Notebooks/
ls -ltrh
scp layer_energy_jagged.pkl bbapi@lxplus.cern.ch:/eos/user/b/bbapi/HGCAL_test_beam_data_analysis/
ls -ltrh
cd pickles/
ls -ltrh
git status
touch .gitignore
vi .gitignore 
vi .gitignore
ls -ltrh checkpoints
:q
vi .gitignore
ls -ltrh
git init
git add .
git commit -m "initial commit"
ls -ltrh A30_test/
ls -ltrh
ls -a
rm -r .git
rm -rf .git
ls -ltrh
ls -a
git status
vi .gitignore
git init
git add .
git commit -m "initial commit"
git branch -M main
git remote add origin https://github.com/Bapi2X22/DRN_training_inference_scripts_Param_GPU.git
git push -u origin main
git status
ls -ltrh
ls -ltrh A100_test
ls -ltrh A100_test/SemiParam/
ls -ltrh A100_test/SemiParam/Data_Inference/
ls -ltrh A100_test/SemiParam/Data_Inference/MC/
ls -ltrh A100_test/SemiParam/Data_Inference/
ls -ltrh A100_test/
ls -ltrh A100_test/predictions_good_data/
ls -ltrh
cd ..
ls -ltrh
cd DRN_AtoGG/
ls -ltrh
cp ../pickles/.gitignore .
ls -ltrh
git status
git remote -v
rm -rf .git
ls -ltrh
git init
ls -a
git add .
git commit -m "initial commit"
git branch -M main
git remote add origin https://github.com/Bapi2X22/DRN_training_script.git
git push -u origin main
git status
cd ..
ls -ltrh
ls -ltrh models
ls -ltrh data_splits/
ls -ltrh
git status
cd ML4HEP_2025/
git status
git add .
git commit -m "update"
git push -u origin main
git status
cd ..
ls -ltrh
cp pickles/.gitignore .
ls -ltrh
vi .gitignore
git status
git init
git add .
rm -rf .git
ls -ltrh
vi .gitignore
git init
git add .
rm -rf .git
ls -ltrh
vi .gitignore
git init
git add .
git commit -m "Initial commit"
rm -rf .git
vi .gitignore
git init
