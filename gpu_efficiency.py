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
import os
import multiprocessing as mpp
import platform
py_version = sys.version
py_version_info = sys.version_info
#
#import pickle
#import json
import h5py
from filelock import FileLock 
#
import subprocess
#import shlex
import dataclasses
import itertools as itp
#
#import numba
#import pandas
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
#
# TODO: GPU_usage_obj() allows non-gpu jobids. Let's filter those. On the one hand, we can use this as the base for a 
#. general TRESUsageIn parser; on the other hand, we say GPUs...
#. usually, this should be handled by the input, but we might also handle on the processing side.
def GPU_usage_selector(
                SINFO_obj=None, jobIDs=[], 
                do_min=False, do_ave=False, do_max=False, do_tot=True, skip_extern=True, 
                sacct_delim='~~', terminal_string='terminating',TRES_size=150,NList_size=100,job_id_size=40,gpu_sku_size=35, chunk_size=1000,
                verbose=False,
                  h5_file=None,
                  h5_dset=None,
                  n_cpu=None,
                  no_hdf5=False,
                  overwite_dset=True
                  ):
    ''''
    #
    # GPU_efficiency prams:
    # do_fetch=True  # for this, I cannot imagine why this would ever be False, so I'm just going to remove it.
    #. SACCT_obj prams: These can be used to construct an HDF5 filename, but it is a lot of parameters to pass, when most of the time
    #. we are MUCH better served to pass a filename. We don't query on those params; we query on JobIds. Note that if there is
    # no HDF5, we need a the full vector of JobIDs.
    #
    # function to select the appropriate GPU_efficiency subclass.
    # @no_hdf5: run the report from SACCT, even if HDF5 exists. Do not load from HDF5.
    '''
    #
    # code to validate and construct an H5 filename can be lifted from SACCT_obj, but we're not going to do that;
    #  we're going to require a filename.
    #
    n_cpu     = int(n_cpu or os.environ.get('OMP_NUM_THREADS', 1))
    #
    # number of CPUs for MPP purposes:
    # don't submit more threads/workers than there will be work. Getting back a len(res)==0 in MPP can throw an error.
    # I think we fixed the bugs that arise from this, but this is probably still a good validation.
    n_cpu_mpp = max(1, min(n_cpu, int(len(jobIDs)/chunk_size)))
    #
    # sanitize jobIDs:
    # It really only makes sense to take allocated, or really completed jobs. We should filter for that on the input.
    #. here, and downstreakm in the GPU_obj class just in case, for now just remove pending arrays, with jobid like
    #. 12234_[17-42%5]. SACCT will recognize this if we strip the %n; it will give us all the array elements if we
    #  strip out the base jobID, but we don't want that because 1) they are not started, and 2) we lose control of 
    #. our query size. just omit anything with '['.

    jobIDs = [s.decode() if isinstance(s,bytes) else s for s in jobIDs if not '[' in (s.decode() if isinstance(s,bytes) else s)]
    #
    h5_dset = h5_dset or 'gpu_data'
    if not h5_file is None and os.path.isfile(h5_file) and not no_hdf5:
        if verbose:
            print('*** Creating SACCT object from HDF5 {}'.format(h5_file))
        #SACCT_obj = hpc_lib.SACCT_data_from_h5(sh5_file, keep_raw_data=False, n_cpu=n_cpus)
        GPU_obj = GPU_usage_obj_hdf5(h5_file=h5_file,h5_dset=h5_dset)
    else:
        if verbose:
            print(f'*** Fetching SACCT GPU Efficiency data directly; n_workers={n_cpu_mpp}')
        #
        #TODO: Dynamicall set which constructor we use and adjust prams accordingly. Check the parameter names; I'm guessing right now.
        gpu_obj_kwargs = {'SINFO_obj':SINFO_obj, 'jobIDs':jobIDs,\
         'do_min':do_min, 'do_ave':do_ave, 'do_max':do_max, 'do_tot':do_tot, 'skip_extern':skip_extern, \
          'sacct_delim':sacct_delim, 'terminal_string':terminal_string, \
          'TRES_size':TRES_size, 'NList_size':NList_size, 'job_id_size':job_id_size, 'gpu_sku_size':gpu_sku_size,\
           'chunk_size':chunk_size, 'verbose':verbose \
           }
        gpu_obj_class = GPU_usage_obj
        #
        if n_cpu_mpp:
        #if n_cpu > 1:
            gpu_obj_class = GPU_usage_obj_parallel
            gpu_obj_kwargs.update({'pool_type':'local', 'n_workers':n_cpu_mpp})
        #
        GPU_obj = gpu_obj_class(**gpu_obj_kwargs)
        #
        # if there's an h5_file and we did not force the query, write hdf5.
        # if we're forcing the query, it's not really clear what we want to accomplish, so let's just turn off
        # destructive things.
        if not h5_file is None and not no_hdf5:
            GPU_obj.export_to_hdf5(h5_file=h5_file, h5_dset=h5_dset, overwrite_dset=overwrite_dset)
        #
        # TODO: if we have an h5 file, write a dataset to it.
        #
    #
    if verbose:
        print('** ', GPU_obj.gpu_data.dtype.names)
    #
    return GPU_obj

class GPU_usage_obj():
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
        #jobIDs = [s.decode() if isinstance(s,bytes) else s for s in jobIDs]
        # conditioon to exclude pending array jobs:
        jobIDs = [s.decode() if isinstance(s,bytes) else str(s) for s in jobIDs \
              if not '[' in ( (s.decode() if isinstance(s,bytes) else s ) ) ]
        skipped_jobs = []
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
        '''
        # @gpu_sku_size (and similar fields): Defines string length for gpu_sku (and similar) field, for HDF5. Note this is not relevant for the SACCT
        #   query, since usind --delimited ignores field length arguments.
        '''
        #
        # TODO: allow, or even encourage SINFO_ob=None input, then compute SINFO_obj from all unque node names.
        SINFO_obj = (SINFO_obj or self.SINFO_obj)
        #
        if jobIDs is None or len(jobIDs)==0:
            jobIDs = self.jobIDs
        # do some safety handling on jobIDs:
        # We might get a JobID like, 24983884_[11-78%13]
        #. 1) we only want completed jobs. Running and unallocated jobs will likely filer off
        #. becaue resources allocations will not be complete. We can submit just the base ID, which will
        #. return all the array elements, but 1) some might be unassigned, and 2) we can overrun our buffers
        #. or max-query allowances. So let's just drop anything with a pending state, or in this case a "["
        #
        # this works, but leaves some numpy artifacts that might be messy and is heavy for small arrays.
        #jobIDs = [s for s in numpy.array(jobIDs).astype(string) if not '[' in s]

        jobIDs = [s.decode() if isinstance(s,bytes) else str(s) for s in jobIDs \
              if not '[' in ( (s.decode() if isinstance(s,bytes) else s ) ) ]
        #
        #
        chunk_size = (chunk_size or self.chunk_size)
        if do_min is None:
            do_min = self.do_min
        if do_ave is None:
             do_ave = self.do_ave
        if do_max is None:
            do_max = self.do_max
        if do_tot is None:
            do_tot = self.do_tot
        TRES_size = (TRES_size or self.TRES_size)
        NList_size = (NList_size or self.NList_size)
        if skip_extern is None:
            skip_extern = self.skip_extern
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
            res = None
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
            except FileNotFoundError:
                RuntimeError(e.stderr)
                if verbose:
                    print('** FileNotFound Error running SACCT subprocess: ', e.stderr)
            except subprocess.CalledProcessError as e:
                RuntimeError(e.stderr)
                if verbose:
                    print('** CalledProcess Error running SACCT subprocess: ', e.stderr)
            if res is None:
                #raise RuntimeError(f'sacct failed (chunk {k_chunk}, jobs {jobids[0]}..{jobids[-1]}): {e}')
                # if we get an empty set, just pass a bogus list. it should 
                # res=[] 
                print(f'*** NoneRes: , sacct_str:: {SACCT_str}')
            #
            # Now, consolidate:
            # Spin through res and aggregate over job steps. Note that res is list-like, so we could do one fast pass
            #  to determine unique JobIDs, then write directly into a properly sized structured array.
            # print('** cols_out: ', output_dtype)
            #
            current_jobID = None
            sub_data = []
            #
            # this causes an error when res is empty, and we don't even use it...
            #len_sacct = len(res)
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
                if '.extern' in vals[0] and skip_extern:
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
                        #break
                        #print(f'** failed assigning output_data[vram], {output_data.dtype.names}, {output_data}')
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
                            gpu_skus = None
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
                    # skip rows with no GPU, or insufficient data:
                    #if not (output_data['gpu_sku'].decode() if isinstance(output_data['gpu_sku'], bytes) \
                    #     else output_data['gpu_sku']) == '' and int(output_data['vram']) > 0:
                    if True:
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
        if gpu_data is None:
            gpu_data = self.gpu_data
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
            if not h5_dset in fout.keys() or (overwrite_dset and h5_dset in fout.keys()):
                #fout.create_dataset(h5_dset, data=gpu_data, maxshape=(None,), chunks=True)
                if (overwrite_dset and h5_dset in fout.keys()):
                    print('** executing del dset.')
                    del fout[h5_dset]
                fout.create_dataset(h5_dset, data=gpu_data, maxshape=(None,), chunks=True)
                #
                # and return, so we don't double-insert:
                return None
        #
        # APPEND or UPSERT:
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
                _create_js_h5(f, dset, records)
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

# To run GPU_usage_obj in parallel and write to an HDF5 file. This only writes to the HDF5;
#. it does not return a GPU_usage_obj() for that, see the GPU_usage_obj_parallel() class

_WORKER_SINFO = None

def _pool_init(sinfo_obj):
    global _WORKER_SINFO
    _WORKER_SINFO = sinfo_obj                # sent once per worker, not once per task

def _pool_work(args):
    job_ids, kwargs = args
    obj = GPU_usage_obj(SINFO_obj=_WORKER_SINFO, jobIDs=list(job_ids), **kwargs)
    return obj.gpu_data

def fetch_gpu_data_parallel(SINFO_obj, jobIDs, h5_file=None, h5_dset='gpu_data',
                            n_workers=None, task_size=500, upsert=True, **kwargs):
    '''
    # Split jobIDs into tasks of `task_size`, fetch them in parallel, write to HDF5 from the main process.
    # **kwargs pass through to GPU_usage_obj (do_max, do_tot, chunk_size, ...).
    '''
    h5_dset = h5_dset or 'gpu_data'
    jobIDs = [j.decode() if isinstance(j, bytes) else str(j) for j in jobIDs]
    n_workers = n_workers or int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    kwargs.setdefault('verbose', False)      # 8 workers printing at once is unreadable
    tasks = [(jobIDs[i:i + task_size], kwargs) for i in range(0, len(jobIDs), task_size)]
    write = upsert_records_to_hdf5 if upsert else append_records_to_hdf5
    #
    n_rows = 0
    with mpp.Pool(n_workers, initializer=_pool_init, initargs=(SINFO_obj,)) as pool:
        for k, arr in enumerate(pool.imap_unordered(_pool_work, tasks), start=1):
            if len(arr):
                write(path=h5_file, records=arr, dset=h5_dset)
                n_rows += len(arr)
            print(f'** task {k}/{len(tasks)}: {len(arr)} rows (total {n_rows})')
    return n_rows

            
class GPU_usage_obj_parallel(GPU_usage_obj):
    '''
    # GPU_usage_obj that fetches its gpu_data in parallel. jobIDs are split into tasks of `task_size`,
    #  each task is fetched by a (serial) GPU_usage_obj in a worker process, and the results are
    #  concatenated (in jobIDs order) into self.gpu_data.
    # @n_workers: number of worker processes; default $SLURM_CPUS_PER_TASK (or 1). For pool_type='mpi', the
    #  default is None (let mpi4py decide; under `python -m mpi4py.futures` the workers are the other MPI ranks).
    # @task_size: number of jobIDs per task.
    # @pool_type: 'local' -> concurrent.futures.ProcessPoolExecutor (one node);
    #  'mpi' -> mpi4py.futures.MPIPoolExecutor (can span nodes). Run MPI as, eg,
    #   srun --export=ALL -n 9 python -m mpi4py.futures my_script.py    # rank 0 runs my_script.py, 8 workers
    #  (--export=ALL matters if the job was submitted from an sh_dev session, which sets SLURM_EXPORT_ENV=NONE.)
    #  As with multiprocessing, the workers import my_script.py, so its main code must be under if __name__ == '__main__':
    # All other arguments are the same as GPU_usage_obj.
    '''
    def __init__(self, SINFO_obj=None, jobIDs=[], n_workers=None, task_size=500, pool_type='local', **kwargs):
        # set these before super().__init__(), which calls self.fetch_gpu_data() if do_fetch
        if not pool_type in ('local', 'mpi'):
            raise ValueError(f"*** ERROR: pool_type must be 'local' or 'mpi', not {pool_type}")
        if n_workers is None and pool_type == 'local':
            n_workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
        self.n_workers = n_workers
        self.task_size = task_size
        self.pool_type = pool_type
        super().__init__(SINFO_obj=SINFO_obj, jobIDs=jobIDs, **kwargs)
    #
    def fetch_gpu_data(self, SINFO_obj=None, jobIDs=None, n_workers=None, task_size=None, pool_type=None, **kwargs):
        SINFO_obj = (SINFO_obj or self.SINFO_obj)
        if jobIDs is None or len(jobIDs)==0:
            jobIDs = self.jobIDs
        jobIDs = [j.decode() if isinstance(j, bytes) else str(j) for j in jobIDs]
        n_workers = (n_workers or self.n_workers)
        task_size = int(task_size or self.task_size)
        pool_type = (pool_type or self.pool_type)
        #
        if len(jobIDs) <= task_size or (pool_type == 'local' and n_workers <= 1):
            return super().fetch_gpu_data(SINFO_obj=SINFO_obj, jobIDs=jobIDs, **kwargs)
        #
        worker_kwargs = {ky: getattr(self, ky) for ky in ('do_min', 'do_ave', 'do_max', 'do_tot', 'skip_extern', 'sacct_delim',
                                                         'terminal_string', 'TRES_size', 'NList_size', 'job_id_size',
                                                         'gpu_sku_size', 'chunk_size')}
        worker_kwargs.update(kwargs)
        worker_kwargs['verbose'] = False     # many workers printing at once is unreadable
        tasks = [(jobIDs[i:i + task_size], worker_kwargs) for i in range(0, len(jobIDs), task_size)]
        #
        if pool_type == 'mpi':
            from mpi4py.futures import MPIPoolExecutor as Executor
        else:
            from concurrent.futures import ProcessPoolExecutor as Executor
        #
        # Executor.map() returns results in task order.
        with Executor(max_workers=n_workers, initializer=_pool_init, initargs=(SINFO_obj,)) as pool:
            arrs = []
            for k, arr in enumerate(pool.map(_pool_work, tasks), start=1):
                arrs += [arr]
                if self.verbose:
                    print(f'** task {k}/{len(tasks)}: {len(arr)} rows')
        return numpy.concatenate(arrs)
    #
#

class GPU_usage_obj_hdf5(GPU_usage_obj):
    '''
    # GPU_usage_obj that loads its gpu_data from an HDF5 file written by GPU_usage_obj.export_to_hdf5()
    #  (or fetch_gpu_data_parallel(), or append_/upsert_records_to_hdf5() ), instead of querying sacct.
    # @h5_file: path to the HDF5 file.
    # @h5_dset: dataset name. Default 'gpu_util' (the export_to_hdf5() default). If that dataset is not found and the
    #  file contains exactly one dataset, that dataset is used (eg, 'gpu_data', the fetch_gpu_data_parallel() default).
    # @jobIDs: optional list or cs-string of jobIDs; if given, only those rows are loaded. Otherwise, load all rows.
    # @use_lock: acquire the same FileLock (h5_file + '.lock') the writers use, so we don't read a partially written file.
    # Settings that describe the data (do_{min,ave,max,tot}, job_id_size, NList_size, gpu_sku_size) are inferred from the
    #  dataset dtype, so self.fetch_gpu_data() (re)reads the file and other methods (eg, export_to_hdf5()) behave as expected.
    # Other arguments are the same as GPU_usage_obj.
    '''
    def __init__(self, h5_file=None, h5_dset='gpu_data', jobIDs=[], SINFO_obj=None, use_lock=True, lock_timeout=600, **kwargs):
        if h5_file is None or not os.path.isfile(h5_file):
            raise FileNotFoundError(f'*** ERROR: HDF5 file not found: {h5_file}')
        # set these before super().__init__(), which calls self.fetch_gpu_data() if do_fetch
        self.h5_file = h5_file
        self.h5_dset = h5_dset
        self.use_lock = use_lock
        self.lock_timeout = lock_timeout
        super().__init__(SINFO_obj=SINFO_obj, jobIDs=jobIDs, **kwargs)
    #
    def _read_h5(self, h5_file, h5_dset):
        with h5py.File(h5_file, 'r') as fin:
            if h5_dset not in fin:
                dsets = [ky for ky in fin.keys() if isinstance(fin[ky], h5py.Dataset)]
                if len(dsets) != 1:
                    raise KeyError(f'*** ERROR: dataset {h5_dset} not in {h5_file}; available datasets: {dsets}')
                if self.verbose:
                    print(f'** dataset {h5_dset} not found; using {dsets[0]}')
                h5_dset = dsets[0]
            self.h5_dset = h5_dset
            return fin[h5_dset][:]
    #
    #
    def fetch_gpu_data(self, h5_file=None, h5_dset=None, jobIDs=None, **kwargs):
        '''
        # Read gpu_data from HDF5 (overrides the sacct query). **kwargs are accepted (and ignored) for compatibility.
        '''
        h5_file = (h5_file or self.h5_file)
        h5_dset = (h5_dset or self.h5_dset)
        if jobIDs is None or len(jobIDs)==0:
            jobIDs = self.jobIDs
        #
        if self.use_lock:
            with FileLock(h5_file + '.lock', timeout=self.lock_timeout):
                gpu_data = self._read_h5(h5_file, h5_dset)
        else:
            gpu_data = self._read_h5(h5_file, h5_dset)
        #
        # optional filter by jobID (stored as bytes):
        if jobIDs is not None and len(jobIDs) > 0:
            jids = numpy.array([j.encode() if isinstance(j, str) else bytes(j) for j in jobIDs])
            gpu_data = gpu_data[numpy.isin(gpu_data['jobid'], jids)]
        #
        # infer data-describing settings from the dtype:
        names = gpu_data.dtype.names
        for s in ('min', 'ave', 'max', 'tot'):
            setattr(self, f'do_{s}', f'gpu_mem_{s}' in names)
        for fld, attr in [('jobid', 'job_id_size'), ('nodelist', 'NList_size'), ('gpu_sku', 'gpu_sku_size')]:
            if fld in names:
                setattr(self, attr, gpu_data.dtype[fld].itemsize)
        #
        if self.verbose:
            print(f'** loaded {len(gpu_data)} rows from {h5_file}::{self.h5_dset}')
        return gpu_data
    #
#
class GPU_SACCT_efficiency_masher():
    '''
    # Mash together a SACCT_obj, SINFO_obj, and GPU_obj to make a one-stop GPU Util-efficiency
    #. dataset.
    # @SACCT_obj: A SACCT_obj, with the jobs data. This could probably be just the jobs_summary data.
    # @SINFO_obj: A SINFO_obj, including the necessary partitions. We could generate this with,
    # SINFO_obj(partition=','.join(numpy.unique(SACCT_obj['partition'])))
    # @GPU_obj: a GPU_usage_obj (or subclass), eg. from GPU_usage_selector().
    # @do_compute: if True, compute self.eff_data on construction; otherwise call self.compute() later.
    #
    # @{}_col: column to use. this will either be a vector of data (which better match SACCT_obj) or a string,
    #. defining a column. For now, we'll leave it as an exercise for the User to get right.
    #
    # The merged/computed array is self.eff_data; the object is array-like over eff_data (indexing, len(), dtype, iteration),
    #  so it can be used mostly like the array the old GPU_efficiency() function returned.
    #
    # TODO: Development plan:
    #. return a rec array/ structured array with, [jobid, nodelist,gpuutil_max, gpumem_max, GPU_mem, GPU_eff]
    # note that for multi-node jobs, the output will be longer than the input, unless we handle that --
    # a statistical aggregation (max(), mean(), etc.), return multiple rows (as described), or return
    # a broadened array -- so gpu_mem, GPU_eff, etc. return a vector. really, each value in that row is a
    # vector, not a scalar. We'll need to see how multi-gpu and multi-node job data are recorded.
    '''
    #
    sacct_cols = ['JobID', 'NNodes', 'NTasks', 'NCPUS', 'NGPUs', 'Elapsed']
    #
    def __init__(self, SACCT_obj=None, SINFO_obj=None, GPU_obj=None, verbose=False,
                 do_max=True, do_tot=True, do_ave=False, do_min=False,
                 do_compute=True):
        '''
        #
        # mashes together SACCT_obu, SINFO_obj, GPU_obj to consolidate and compute GPU efficiency relevant
        #. columns.
        # TODO: ? add gpu_mem_col=None, gpu_util_col=None,  ? to specify which is our "mem" and "util" col?
        #. abstract the query to take the pram and just return "mem_eff" and "util_eff" ? 
        '''
        #
        if GPU_obj is None:
            GPU_obj = GPU_usage_selector(SINFO_obj=SINFO_obj, jobIDs=numpy.unique(SACCT_obj['JobID']).astype(str),
            do_min=do_min, do_ave=do_ave, do_max=do_max, do_tot=do_tot, skip_extern=True)
#                sacct_delim='~~', terminal_string='terminating',TRES_size=150,NList_size=100,job_id_size=40,gpu_sku_size=35, chunk_size=1000,
#                verbose=False,
        # 
        self.__dict__.update({ky:vl for ky,vl in locals().items() if not ky in ('self', '__class__')})
        self.eff_data = None
        #
        if do_compute:
            self.eff_data = self.compute()
        #
    ######
    # assign array-like functions to eff_data
    #
    def __getitem__(self, *args, **kwargs):
        return self.eff_data.__getitem__(*args, **kwargs)
    def __setitem__(self, *args, **kwargs):
        return self.eff_data.__setitem__(*args, **kwargs)
    def __iter__(self, *args, **kwargs):
        return self.eff_data.__iter__(*args, **kwargs)
    def __len__(self, *args, **kwargs):
        return self.eff_data.__len__(*args, **kwargs)
    @property
    def dtype(self):
        return self.eff_data.dtype
    #
    def get_SINFO_obj(self, GPU_obj=None):
        '''
        # NOTE: We might include something like this into SACCT_obj(), to include node type data.
        # in principle, we might append --partition= and --node= SINFO_obj, but in the end the whole point is to get
        #  the node information for jobs in this dataset, so let's just get the --node={nodelist} version.
        '''
        GPU_obj = GPU_obj if GPU_obj is not None else self.GPU_obj
        #
        node_list = list(set( [n for nl in GPU_obj['nodelist'] for n in hpc_nlp.expand_nodelist(nl)] ))
        return hpc_lib.SINFO_obj(partition=None, sinfo_prams={'--Node':'', '--node':node_list}, Format_fields='node',
                        verbose=False, do_sinfo=True)
        # partitions = numpy.unique(SACCT_obj['partition'])
        # SINFO_obj = hpc_lib.SINFO_obj(partition=','.join(partitions), sinfo_prams={'--Node':''}, Format_fields='node',
        #                 verbose=False, do_sinfo=True)
    #
    def get_working_arrays(self, SACCT_obj=None, GPU_obj=None, verbose=None):
        '''
        # Pare down SACCT_obj and GPU_obj to valid, cross-represented jobs, sorted by JobID, so rows match 1:1.
        # Returns (SACCT_obj_working, GPU_obj_working).
        #
        # We are assuming only one row per JobID, for both arrays. We need to either enforce
        # that or be more rigorous -- compute without that assumption.
        '''
        SACCT_obj = SACCT_obj if SACCT_obj is not None else self.SACCT_obj
        GPU_obj   = GPU_obj if GPU_obj is not None else self.GPU_obj
        verbose   = self.verbose if verbose is None else verbose
        #
        #ix_sacct = (numpy.logical_and(SACCT_obj['NodeList']!='', SACCT_obj['NGPUs']>0) )
        #ix_sacct = (numpy.logical_and(SACCT_obj['Elapsed'] > 0., SACCT_obj['NGPUs']>0) )
        ix_sacct = (SACCT_obj['NGPUs'] > 0.)
        ix_gpu   = (GPU_obj['nodelist'].astype(str) != '')
        #
        SACCT_obj_working = SACCT_obj[ix_sacct]
        GPU_obj_working   = GPU_obj[ix_gpu]
        #
        # Select only SACCT_obj jobs cross-represented in GPU_obj:
        # NOTE: compare JobIDs as decoded str. SACCT JobID may be object/str (direct sacct) or bytes (HDF5), and
        #  GPU_obj jobid is bytes; numpy.isin() of str vs bytes never matches.
        sacct_jids = self._jids_as_str(SACCT_obj_working['JobID'])
        gpu_jids   = self._jids_as_str(GPU_obj_working['jobid'])
        ix_sacct_in_gpu = numpy.isin(sacct_jids, gpu_jids)
        ix_gpu_in_sacct = numpy.isin(gpu_jids, sacct_jids)
        SACCT_obj_working, sacct_jids = SACCT_obj_working[ix_sacct_in_gpu], sacct_jids[ix_sacct_in_gpu]
        GPU_obj_working,   gpu_jids   = GPU_obj_working[ix_gpu_in_sacct], gpu_jids[ix_gpu_in_sacct]
        #
        # Now, sort each (sub-) array by JobID:
        SACCT_obj_working = SACCT_obj_working[numpy.argsort(sacct_jids)]
        GPU_obj_working   = GPU_obj_working[numpy.argsort(gpu_jids)]
        #
        if verbose:
            # Diagnostics:
            print('DEBUG Len()s: ', len(SACCT_obj_working), len(GPU_obj_working) )
            print('DEBUG: uniques: ', len(numpy.unique(SACCT_obj_working['JobID'])), len(numpy.unique(GPU_obj_working['jobid'])) )
            #
            n_errors = 0
            for j1, j2 in zip(SACCT_obj_working['JobID'].astype(str), GPU_obj_working['jobid'].astype(str)):
                if j1 != j2:
                    print(f"ERROR, not equal! {j1} != {j2}")
                    n_errors += 1
                #
            print(f'*** JID Errors: {n_errors}')
        #
        return SACCT_obj_working, GPU_obj_working
    #
    def compute(self, SACCT_obj=None, SINFO_obj=None, GPU_obj=None, verbose=None):
        '''
        # Mash together SACCT_obj.jobs_summary and gpu_data, joining on JobID (matching records should be 1:1),
        #  and compute efficiencies. Returns the merged structured array (also the value of self.eff_data,
        #  when called from __init__).
        '''
        SACCT_obj = SACCT_obj if SACCT_obj is not None else self.SACCT_obj
        GPU_obj   = GPU_obj if GPU_obj is not None else self.GPU_obj
        verbose   = self.verbose if verbose is None else verbose
        #
        if SACCT_obj is None:
            print('** EXCEPTION: SACCT_obj required')
            return None
        #
        # For now, let's explicitly requrie GPU_usage_obj as an input. Eg.:
        # gep.GPU_usage_selector(h5_file='/scratch/users/myoder96/sacct_data/test_gpu_obj_new.h5',
        #                                    SINFO_obj=SINFO_obj, jobIDs=gpu_jobids_from_SACCT, verbose=True, overwite_dset=True
        #                                   )
        if GPU_obj is None:
            print('*** GPU_usage_obj is requuired.')
            return None
        #
        SINFO_obj = SINFO_obj if SINFO_obj is not None else self.SINFO_obj
        if SINFO_obj is None:
            SINFO_obj = self.get_SINFO_obj(GPU_obj=GPU_obj)
        self.SINFO_obj = SINFO_obj
        #
        SACCT_obj_working, GPU_obj_working = self.get_working_arrays(SACCT_obj=SACCT_obj, GPU_obj=GPU_obj, verbose=verbose)
        #
        if verbose:
            print('dtype SACCT_obj: ', SACCT_obj.dtype.names)
            print('dtype GPU_obj: ', GPU_obj.dtype.names)
            print('dtype SINFO_obj: ', SINFO_obj.dtype.names)
        #
        # This will work, so long as there are not any multi-node jobs. For multiple node jobs, we can't explicitly
        #. break out which GPUs on which nodes, how much memory assigned to each, etc. so just take the average.
        #. Will not affect 1-gpu or 1-node jobs.
        #
        # create and fill a return data type manually. This should avoid an extra copy and be faster
        #  than rfn.append_fields().
        sacct_dtype = [(nm, SACCT_obj_working.dtype[nm]) for nm in self.sacct_cols]
        gpu_dtype = [(nm, GPU_obj_working.dtype[nm]) for nm in GPU_obj.dtype.names]
        #
        new_dtype = sacct_dtype + gpu_dtype + [('gpu_vram_mean', float)]
        if verbose:
            print('** DEBUG: ', new_dtype)
        fast_ary = numpy.empty(len(SACCT_obj_working), dtype=new_dtype )
        #
        for nm,tp in sacct_dtype:
            fast_ary[nm] = SACCT_obj_working[nm]
        for nm in GPU_obj_working.dtype.names:
            fast_ary[nm] = GPU_obj_working[nm]
        #
        # We need a name for this col that does not conflict (sound like) the
        #. min_, ave_, max_, tot_, or with TRESUTIL "vram" (which is the regular 
        # system "virtual" memory), and conveys that the value is the Mean
        # GPU vRAM. 
        fast_ary['gpu_vram_mean'] = [self._mean_gpu_mem(SINFO_obj, nl) for nl in GPU_obj_working['nodelist']]
        #
        return fast_ary
    #
    @staticmethod
    def _jids_as_str(jids):
        # JobIDs -> numpy str ('U') array, from str, bytes ('S'), or object arrays of either.
        return numpy.array([j.decode() if isinstance(j, bytes) else str(j) for j in jids], dtype=str)
    #
    @staticmethod
    def _mean_gpu_mem(SINFO_obj, nodelist):
        try:
            return SINFO_obj.get_mean_gpu_mem(nodelist=nodelist)
        except Exception as e:
            print(f'**Mean_GPU_Mem error:: NodeList: {nodelist} :: {e}')
            return numpy.nan
