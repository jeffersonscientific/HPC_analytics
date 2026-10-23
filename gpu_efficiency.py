# functions, classes, and other helper bits for HPC_analytics notebooks and other libs.
#
import os
import math
import numpy
import numpy.lib.recfunctions as nrf
#
import scipy
import scipy.constants
#import matplotlib
import matplotlib.dates as mpd
#import pylab as plt
import datetime as dtm
import zoneinfo
#
# 2026-08-2024 yoder: handle python@3.9 --> @3.12 transition: just import zoneinfo and use 
#.  zoneinfo.ZoneInfo or dtm.timezone.utc instead of pytz .
import sys
import platform
py_version = sys.version
py_version_info = sys.version_info
#
import multiprocessing as mpp
import pickle
import json
import h5py
from filelock import FileLock 
#
import subprocess
import shlex
import dataclasses
import itertools as itp
#
#import numba
import pandas
#

try:
    from . import hpc_lib as hpc_lib
except:
    import hpc_lib as hpc_lib

try:
    from . import nodelist_parser as hpc_nlp
except:
    import nodelist_parser as hpc_nlp
#

class GPU_efficiency_obj():
    def __init__(self, SINFO_obj=None, jobIDs=[], do_min=False, do_ave=False, do_max=False, do_tot=True, skip_extern=True, sacct_delim='~~', terminal_string='terminating',TRES_size=150,NList_size=100,job_id_size=40,gpu_sku_size=35, chunk_size=1000,
                do_fetch=True, verbose=False):
        '''
        # @skip_extern: skip the .extern row, because it does not usually represent real job activity
        #  and can mess up averages.
        # SACCT_obj will remain external. We might want to pass it in to compare other variables, but I think it will
        #  be better to keep the whole thing lighter.
        #
        # @SINFO_obj: SINFO_obj that contains all the hostnames. Note that this might be a little bit tricky
        #  for non-partition type reports. We'll need to do something like SI=SINFO_obj(partition="gpu,owner")
        # @jobids: list or cs-string of jobIDs. In the future we might allow other methods to query more efficiently.
        #     Eg., if we're running a report for a GPU only partition, all jobs should includg GPUs (except they won't)
        # do_{agg}: do TRESUsageIn{min, ave, max, tot}
        # @sacct_delim: SACCT delimiter. some care to be taken to avoid something that might appear in output. We probably will
        #  not collect job-name, or other user defined fields, so this could probably be something simpler like \t.
        # @{TRES,NList,job_id,gpu_sku}_size: length of those fields (N -> Node), in characters. Short values might truncate
        # some cases; long values will increase download size/burden and increase memory+storage requirements.
        # @terminal_string: string value we append to the end of the SACCT output list to terminate reading the last entry.
        '''
        #
        if isinstance(jobIDs, bytes):
            jobIDs = jobIDs.decode()
        if isinstance(jobIDs, str):
            jobIDs = jobIDs.replace(' ', '').split(',')
        jobIDs = [s.decode() if isinstance(s,bytes) else s for s in jobIDs]
        skipped_jobs = []
        #
        # TODO: get some data types from types map?
        #
        # # WE could use a simpler delimiter for this, since we don't collect jobname.
        # sacct_delim='~~'
        # terminal_string='terminating'   # string added to end of output, to tell script to stop summarizing.
        # TRES_size  = 150
        # NList_size = 100
        # job_id_size=40
        # gpu_sku_size=35
        #
        self.__dict__.update({ky:vl for ky,vl in locals().items() if not ky in ('self', '__class__')})
        #
        # Now, fetch data, etc.
        #gpu_data = numpy.empty(0,)
        if do_fetch:
            self.gpu_data = self.fetch_gpu_data()
        #
    ######
    # assign array-like functions to gpu_data
    #
    def __getitem__(self, *args, **kwargs):
        return self.gpu_data.__getitem__(*args, **kwargs)
    def __setitem__(self, *args, **kwargs):
        return self.gpu_data.__setitem__(*args, **kwargs)
    def __iter__(self, *args, **kwargs):
        return self.gpu_data.__iter__(*args, **kwargs)
    #
    def __len__(self, *args, **kwargs):
        return self.gpu_data.__len__(*args, **kwargs)
    @property
    def dtype(self):
        return self.gpu_data.dtype
        
    #
    def fetch_gpu_data(self, SINFO_obj=None, jobIDs=[], do_min=False, do_ave=False, do_max=False, do_tot=True, sacct_delim='~~', terminal_string='terminating', skip_extern=True,TRES_size=150,NList_size=100, gpu_sku_size=45, job_id_size=40, chunk_size=None,
                      verbose=False):
        #
        SINFO_obj = (SINFO_obj or self.SINFO_obj)
        if jobIDs is None or len(jobIDs)==0:
            jobIDs = self.jobIDs
        chunk_size = (chunk_size or self.chunk_size)
        do_min = (do_min or self.do_min)
        do_ave = (do_ave or self.do_ave)
        do_max = (do_max or self.do_max)
        do_tot = (do_tot or self.do_tot)
        TRES_size = (TRES_size or self.TRES_size)
        NList_size = (NList_size or self.NList_size)
        skip_extern = (skip_extern or self.skip_extern)
        job_id_size = (job_id_size or self.job_id_size)
        gpu_sku_size = (gpu_sku_size or self.gpu_sku_size)
        sacct_delim = (sacct_delim or self.sacct_delim)
        terminal_string = (terminal_string or self.terminal_string)
        verbose = (verbose or self.verbose)
        
        #
        # TODO: handle all the input variables and also anything we set up in __init__, eg. jobids, delim, TRES_size, etc.
        #
        sacct_dtype  = [(f'jobid', f'S{job_id_size}'), ('nodelist', f'S{NList_size}')]
        output_dtype = [(f'jobid', f'S{job_id_size}'), ('nodelist', f'S{NList_size}'), ('vram', int), ('gpu_sku', f'S{gpu_sku_size}')]
        #
        #TRES_cols_out = []
        for tf, s in [(do_min, 'Min'), (do_ave, 'Ave'), (do_max, 'Max'), (do_tot, 'Tot')]:
            if tf:
                sacct_dtype += [(f'TRESUsageIn{s}', f'S{TRES_size}')]
                s = s.lower()
                #TRES_cols_out += f'gpu_mem_{s},gpu_util_{s},energy_{s}'.split(',')
                # do not use --noconvert, so memory is returned like xxxK, which we can eaily convert and saves some chars and a shorter
                # integer variable here. Then... dunno. Do we store it in its raw value, or assume *1024 ?
                output_dtype += [(f'gpu_mem_{s}', int), (f'gpu_util_{s}', int), (f'energy_{s}', int)]
        #
        sacct_dtype_list = sacct_dtype.copy()
        sacct_dtype = numpy.dtype(sacct_dtype)
        output_dtype = numpy.dtype(output_dtype)
        jobs_summary = []     # our eventual output; it will start as a list object, for simplicity.
        #
        # Serialize in chunks:
        # Allow to break this up into smaller sub-queries. Arguably, the simpler way to do this is to wrap this function in
        #  a loop, but then we have to repeat all of the dtype, etc. calcs -- which is not much overhead, but in principle wasteful.
        #  Instead, we add one layer of indent (and it appears to work quite well).
        #jobids = jobIDs
        # TODO: Add a dump_to_HDF5() class that exports the array contents to HDF5 as it goes and clears the memory array,
        #  on a per-chunk basis. Of course, this can also be achieved more modularly by looping over multiple instances of the object.
        for k_chunk, jobids in enumerate(itp.batched(jobIDs, chunk_size)):
            if verbose:
                print(f'** DEBUG chunk[{k_chunk}][{k_chunk*chunk_size}:{(k_chunk+1)*chunk_size}]: {jobids[0:10]}')
            #
            # --noconvert: return mem, etc. in bytes, so everything is handled the same way.
            # turns out that %{width} is ignored wiht -p, so we can eliminate that complexity:
            #SACCT_str = f'sacct --allusers -p --delimiter={sacct_delim} --job={",".join(jobids)} --format={",".join([f'{n}%{t[1:]}' for n,t in sacct_dtype_list])}'
            SACCT_str = f'sacct --allusers -p --delimiter={sacct_delim} --job={",".join(jobids)} --format={",".join([f'{n}' for n,t in sacct_dtype_list])}'
            #print('** SACCT_str: ', SACCT_str)
            #
            cmd = SACCT_str.split(' ')
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
            except FileNotFoundError:
                RuntimeError(e.stderr)
            except subprocess.CalledProcessError as e:
                RuntimeError(e.stderr)
            #
            # Now, consolidate:
            # Spin through res and aggregate over job steps. Note that res is list-like, so we could do one fast pass
            #  to determine unique JobIDs, then write directly into a properly sized structured array.
            #
            
            #
            # print('** cols_out: ', output_dtype)
            #
            current_jobID = None
            sub_data = []
            #
            len_sacct = len(res)
            #
            # Spin the SACCT results. Note, we add a bogus entry to the end of the array, to trigger the summary sequence.
            terminating_string = f'{terminal_string}{sacct_delim}line{sacct_delim}' + sacct_delim.join(["null" for _ in output_dtype.names[2:]])
            #print('** terminating_string: ', terminating_string )                                                                                              
            for k_rw, line in enumerate(res + [terminating_string] ):
            # just add a minimal row and catch the {terminal_string} value.
            #for k_rw, line in enumerate(res + [f'{terminal_string}{sacct_delim}line{sacct_delim}'] ):   
                # can't read, 'cause it's a list. just have to spin it. also, means we already loaded it into memory...
                #line = res.readline()
                # parse in place, to conserve memory.
                # note: 1) the first row, no decorator (job step), just shows basic job info
                #       2) .batch and .{n} show TRES,etc. for the "batch" (head-rank) and job steps.
                #       3) .extern can usually be skipped.
                #
                vals = line.split(sacct_delim)
                # if this_jobID.endswith('.ext') and skip_extern:
                if '.extern' in vals[0]:
                    continue
                #print(f'** ** DEBUG[{k_rw}]: vals::  {vals}')
                #
                # separate jobID and step.
                this_jobID = vals[0]
                this_job_step=None
                if '.' in this_jobID:
                    this_jobID, this_job_step = this_jobID.split('.')
                #
                if this_jobID.lower() == 'jobid':
                    #print(f'*** First row, columns:: {this_jobID}, [{k_rw}]')
                    sacct_cols = vals
                    continue
                #
                # Handle first row:
                # NOTE: If we query with column headers, we can actually use the first row (col headers) to
                # trigger the "new jobID" 
                if current_jobID is None:
                    # first row.
                    current_jobID = this_jobID
                    job_data = {ky:[] for ky in output_dtype.names}
                #
                # Detect the end of the job and aggregate:
                if this_jobID != current_jobID: # or not line or k_rw==(len_sacct):
                    # End of a job; aggregate.
                    # We can get some bogus entries, but they are difficult to handle elegantly, so let's just handle any errors
                    #  or exceptions, then add conditions to either insert the row into the output or log it as bogus.
                    #
                    # when the GPU assignment breaks, we get int(1) values for gpu_mem, etc. Maybe this should be
                    #  more rigorously initialized? Or maybe it should just be a dict() type? Or... they are canceled jobs
                    # or otherwise jobs that did not run. Let's catch that -- probaly if no gpu_sku, then skip.
                    #
                    output_data = numpy.zeros(1, dtype=output_dtype)
                    output_data['jobid'] = current_jobID
                    #print('** DEBUG: ', job_data['nodelist'])
                    output_data['nodelist'] = hpc_nlp.compress_nodelist(list(set( job_data['nodelist'] )))
                    #
                    # A problem is that a job -- especially one with a non-standard architecture (eg, big MPI job + GPU for
                    #  analysis between iterations) might return a bogus nodelist, so some nodelist-based functions or queries
                    # will fail. Also, pending jobs, or otherwise jobs that went unassigned will not have nodelist, gpu_sku, 
                    # and/or other features.
                    
                    #print('** DEBUG:: ', SINFO_obj.get_mean_gpu_mem( str(output_data['nodelist'].astype(str))))
                    #output_data['vram'] = SINFO_obj.get_mean_gpu_mem( str(output_data['nodelist'].astype(str)) )
                    try:
                        # print('*** ', SINFO_obj.get_mean_gpu_mem( str(output_data['nodelist'].astype(str)) ))
                        # print('*** ', type(SINFO_obj.get_mean_gpu_mem( str(output_data['nodelist'].astype(str)) )))
                        # break
                        #print(f'** ** DEBUG [{k_rw}]:: ', str(output_data['nodelist'].astype(str)), numpy.shape(output_data['nodelist'] ) )
                        #print('** DEBUG:: ', SINFO_obj.get_mean_gpu_mem( output_data['nodelist'][0].astype(str) ) )
                        output_data['vram'] = SINFO_obj.get_mean_gpu_mem( output_data['nodelist'][0].astype(str) )
                    except:
                        if verbose:
                            print(f'** failed assigning output_data[vram], {output_data.dtype.names}, {output_data}')
                            break
                    #
                    # TODO: How to handle this? default to None, or leave the zeros() default and just don't reassign -- which should
                    #  be blank.
                    #gpu_skus = None
                    try:
                        gpu_skus = ','.join(list(set([sku for sku in 
                               [SINFO_obj.get_node_features(n).get('GPU_SKU',None) for n in job_data['nodelist']] if not sku is None])) )
                        output_data['gpu_sku'] = gpu_skus
                    except:
                        if verbose:
                            print(f'** failed assigning GPU_SKU, {output_data.dtype.names}, {output_data}')
                    #output_data['gpu_sku'] = gpu_skus
                    #
                    # note the dict.setdefult(base, {new_dict}) syntax, to upate with a possibly partial list.
                    for j, cl in enumerate(sacct_dtype.names):
                        if cl.startswith('TRESUsageIn'):
                            tres_type = cl[11:].lower()
                            #tres_vals = parse_tres(rw[j])
                            #
                            output_data[f'gpu_mem_{tres_type}'] = 0
                            if len(job_data[f'gpu_mem_{tres_type}'])>0:
                                output_data[f'gpu_mem_{tres_type}']    = numpy.max(job_data[f'gpu_mem_{tres_type}'])
                            output_data[f'gpu_util_{tres_type}'] = 0    
                            if len(job_data[f'gpu_util_{tres_type}'])>0:
                                output_data[f'gpu_util_{tres_type}']   = numpy.mean(job_data[f'gpu_util_{tres_type}'])
                            output_data[f'energy_{tres_type}'] = 0    
                            if len(job_data[f'energy_{tres_type}'])>0:
                                output_data[f'energy_{tres_type}'] = numpy.sum(job_data[f'energy_{tres_type}'])                                                                                 
                    #
                    # TODO: add conditional logic here. if (gpu_sku is valid) and (nodelist is valid): then insert else pass...
                    jobs_summary += [output_data]
                    # reset:
                    job_data = {ky:[] for ky in output_dtype.names}
                    #k_0 = k
                    current_jobID = this_jobID
                #
                #print(f'** DEBUG: jobIDs: {this_jobID}, {current_jobID}, {terminal_string}')
                #if this_jobID==terminal_string:
                #    break
                # we probaly need to handle string, list, etc. for nodelist:
                #print('** DEBUG nodelist vals: ', vals[1])
                job_data['nodelist'] += hpc_nlp.expand_nodelist(vals[1])
                #print('** DEBUG nodelist vals (after): ', job_data['nodelist'])
                
                #
                # do TRESUsage cols:
                # We could also be more explicit, like for treu in ['TRESUsageInMin', 'TRESUsageInAve', ...]:
                # for 
                for j,cl in enumerate(sacct_dtype.names):
                    #print('** DEBUG: cl: ', cl)
                    if cl.startswith('TRESUsageIn'):
                        tres_type = cl[11:].lower()
                        #tres_vals = parse_tres(vals[j])
                        #
                        #print(f'** [{k_rw}] {cl} :: {vals}')
                        tres_data = {t:v for pair in vals[j].split(',') if '=' in pair for t, v in [pair.split('=')]}
                        #print('** DEBUG: tres_data: ', tres_data)
                        #
                        for ky1, ky2 in [('gres/gpumem', f'gpu_mem_{tres_type}'), ('gres/gpuutil', f'gpu_util_{tres_type}'), ('energy', f'energy_{tres_type}')]:
                            if ky1 in tres_data.keys():
                                job_data[ky2] += [int(hpc_lib.kmg_to_num(tres_data[ky1]) )]
                    
        #return numpy.array(jobs_summary, dtype=output_dtype)
        if not jobs_summary or len(jobs_summary)==0:
            return numpy.zeros(0, dtype=output_dtype)
        return numpy.concatenate(jobs_summary)
        #return res
        
    def export_to_hdf5(self, h5_file=None, h5_dset='gpu_util', gpu_data=None, overwrite_file=False, overwrite_dset=False, upsert=False):
        '''
        # export jobs_summary to HDF5. Create the HDF5 if it does not exist or overwrite==True, otherwise append.
        # @h5_ file and dset: file and dataset objects, ie jobssummary --> file.dataset
        # @jobs_summary: input data
        # @overwrite: force overwrite/new file
        # @upsert: use upsert() function, to avoid duplicate rows. This is safer, but slower.
        '''
        #
        gpu_data = (gpu_data or self.gpu_data)
        #
        if os.path.exists(h5_file) and not os.path.isfile(h5_file):
            print(f'*** ERROR {h5_file} exists, but is not a file.')
            return None
        if not os.path.exists(h5_file) or overwrite_file:
            # create a new file and dataset:
            with h5py.File(h5_file, 'w') as fout:
                fout.create_dataset(h5_dset, data=gpu_data, maxshape=(None,), chunks=True)
                # compression='gzip', compression_opts=4    #optional
            #
            return None
        #
        # we have a file. Is there a dataset in it?
        with h5py.File(h5_file, 'a') as fout:
            if not h5_dset in fout.keys():
                fout.create_dataset(h5_dset, data=gpu_data, maxshape=(None,), chunks=True)
        # Otherwise, we want to append_ or upsert_ records.
        if upsert:
            return upsert_records_to_hdf5(path=h5_file, records=gpu_data, dset=h5_dset)
        else:
            return append_records_to_hdf5(path=h5_file, records=gpu_data, dset=h5_dset)
        # return upsert_records_to_hdf5(path=h5_file, records=gpu_data, dset=h5_dset)

def _create_js_h5(f, name, records):
    return f.create_dataset(
        name, data=records, maxshape=(None,),
        chunks=True)
    #, compression="gzip", compression_opts=4,
    #)
 

def _conform_hdf5(records, target_dtype):
    """
    # Match `records` to the dataset's dtype, or raise if that isn't safe.
    # @records: new records, to add to an existing HDF5
    # @target_dtype: dtype of target object.
    """
    if records.dtype == target_dtype:
        return records
    if records.dtype.names != target_dtype.names:
        raise ValueError(f"Field mismatch:\n  file: {target_dtype.names}\n  new:  {records.dtype.names}")
    # Same fields: check that casting won't truncate strings
    for name in target_dtype.names:
        src, dst = records.dtype[name], target_dtype[name]
        if src.kind == "S" and src.itemsize > dst.itemsize:
            longest = np.char.str_len(records[name]).max()
            if longest > dst.itemsize:
                raise ValueError(f"'{name}' needs {longest} bytes; file stores {dst}")
    return records.astype(target_dtype)

def append_records_to_hdf5(path, records, dset="jobs", timeout=600):
    records = numpy.asarray(records)
    with FileLock(path + ".lock", timeout=timeout):
        with h5py.File(path, "a") as f:
            if dset not in f:
                _create_js_h5(f, dset, records)      # dtype comes from the array
                return
            d = f[dset]
            records = _conform_hdf5(records, d.dtype)
            n = d.shape[0]
            d.resize(n + len(records), axis=0)
            d[n:] = records
        #
    #
    return None
#
def upsert_records_to_hdf5(path, records, dset="jobs", timeout=600):
    """Overwrite rows with a matching jobid; append the rest."""
    records = numpy.asarray(records)
    with FileLock(path + ".lock", timeout=timeout):
        with h5py.File(path, "a") as f:
            if dset not in f:
                _create(f, dset, records)
                return
            d = f[dset]
            records = _conform_hdf5(records, d.dtype)
            index = {j: i for i, j in enumerate(d["jobid"][:])}  # reads only the jobid column
            new = []
            for r in records:
                i = index.get(r["jobid"])
                if i is None:
                    new.append(r)
                else:
                    d[i] = r
            if new:
                n = d.shape[0]
                d.resize(n + len(new), axis=0)
                #d[n:] = np.array(new, dtype=DTYPE)
                d[n:] = numpy.array(new, dtype=d.dtype)
    return None
            