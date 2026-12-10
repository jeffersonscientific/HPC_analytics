'''
# Compute a SACCT_obj for a partition (default: serc, 180 days ending today), write it to HDF5, then compute
#  GPU_efficiency data for its GPU jobs (NGPUs>0 and Elapsed>0) and write that into the same HDF5 file as
#  another dataset (default: 'gpu_data').
# The HDF5 file name follows hpc_lib.get_sacct_direct_or_hdf5(), eg,
#   sacct_data_pSERC_gNONE_uNone_20260513_20261109.h5
# If that file already exists, the SACCT_obj is loaded from it instead of re-querying sacct (use --no_hdf5 to force
#  a new query), so a failed GPU step can be rerun without repeating the SACCT step.
#
# Usage (inside a Slurm job; see batch_compute_sacct_gpu_h5.sh):
#   python3 compute_sacct_gpu_h5.py --partition=serc --report_len_days=180
#   srun --export=ALL -n 9 python3 -m mpi4py.futures compute_sacct_gpu_h5.py --pool_type=mpi
'''
import os
import sys
import argparse
import datetime as dtm
import numpy
#
import hpc_lib
import gpu_efficiency as gpe
#
def main(partition='serc', report_len_days=180, sacct_data_path='/scratch/users/myoder96/sacct_data',
         gpu_dset='gpu_data', n_cpu=None, pool_type='local', task_size=500, no_hdf5=False, verbose=True):
    #
    n_cpu = n_cpu or int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    end_dtm = dtm.datetime.now()
    start_date = end_dtm.date() - dtm.timedelta(days=report_len_days)
    # same name get_sacct_direct_or_hdf5() would build; we construct it here so we know where to write the GPU data.
    sacct_h5_file = os.path.join(sacct_data_path,
                                 f'sacct_data_p{str(partition).upper()}_gNONE_uNone_{start_date:%Y%m%d}_{end_dtm:%Y%m%d}.h5')
    #
    # 1, 2: SACCT_obj -> HDF5
    print(f'** SACCT_obj for partition={partition}, {start_date} - {end_dtm.date()}: {sacct_h5_file}', flush=True)
    SACCT_obj = hpc_lib.get_sacct_direct_or_hdf5(partition=partition, end_dtm=end_dtm, report_len_days=report_len_days,
                                                 sacct_data_path=sacct_data_path, sacct_h5_file=sacct_h5_file,
                                                 n_cpu=n_cpu, no_hdf5=no_hdf5, verbose=verbose)
    js = SACCT_obj.jobs_summary
    #
    # 3: GPU_efficiency for GPU jobs -> same HDF5
    jobids_gpu = js['JobID'][numpy.logical_and(js['NGPUs'] > 0, js['Elapsed'] > 0.)]
    print(f'** {len(js)} jobs; {len(jobids_gpu)} GPU jobs. Fetching GPU data ({pool_type}, n_cpu={n_cpu})', flush=True)
    #
    SINFO_obj = hpc_lib.SINFO_obj(partition=partition, sinfo_prams={'--Node':''}, Format_fields='node')
    gpu_obj = gpe.GPU_usage_obj_parallel(SINFO_obj=SINFO_obj, jobIDs=jobids_gpu, pool_type=pool_type,
                                              n_workers=(n_cpu if pool_type == 'local' else None), task_size=task_size,
                                              do_max=True, do_tot=True, verbose=verbose)
    print(f'** {len(gpu_obj)} GPU rows. Writing {sacct_h5_file}::{gpu_dset}', flush=True)
    gpu_obj.export_to_hdf5(h5_file=sacct_h5_file, h5_dset=gpu_dset, overwrite_dset=True)
    #
    return sacct_h5_file
#
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compute SACCT_obj + GPU_efficiency data and write both to one HDF5 file.')
    parser.add_argument('--partition', default='serc')
    parser.add_argument('--report_len_days', type=int, default=180)
    parser.add_argument('--sacct_data_path', default='/scratch/users/myoder96/sacct_data')
    parser.add_argument('--gpu_dset', default='gpu_data')
    parser.add_argument('--n_cpu', type=int, default=None, help='default: $SLURM_CPUS_PER_TASK')
    parser.add_argument('--pool_type', default='local', choices=['local', 'mpi'])
    parser.add_argument('--task_size', type=int, default=500)
    parser.add_argument('--no_hdf5', action='store_true', help='query sacct even if the HDF5 file already exists')
    args = parser.parse_args()
    #
    h5_file = main(**vars(args))
    print(f'** done: {h5_file}')
