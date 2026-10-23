###
# Generate PPTX sacct-partition report
###

import numpy
import numpy.lib.recfunctions as nrf
import scipy
import math
import matplotlib as mpl
import matplotlib.dates as mpd
import pylab as plt
import datetime as dtm
import zoneinfo
import multiprocessing as mpp
import pickle
import sys
import platform
import os
#
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

py_version = sys.version
py_version_info = sys.version_info
#
import argparse
import dataclasses
#
import pptx
from pptx.enum.text import PP_ALIGN
from pptx.enum.text import PP_ALIGN
from pptx.enum.text import MSO_VERTICAL_ANCHOR
#
#import HPC_analytics.hpc_lib as hpc_lib
#import hpc_lib
# use this syntax to force the path-relative import. If we start doing a pip install, we might
#. be able to/need to change this to the regular "import hpc_lib" syntax
# which of these works seems to depend on how we load it -- eg, batch job vs notebook

#import hpc_lib
try:
    from . import hpc_lib
except:
    import hpc_lib
#
# template data; margins in inches.
pptx_template_profiles = {'simple_crimson':
                        {'margin_left':.5, 'margin_right':0., 'margin_top':0., 'margin_bottom':0., 'pathname':'pptx_templates/SRC_simple_red_block_template.pptx' }
                        }
GB=1024.**3.
#
# def run_partition_pptx(partition=None, group=None, user=None, 
#                           start_dtm=None, end_dtm=None, report_len_days=None, n_cpus=None,
#                           delim_sacct=None, sacct_data_path=None,
#                           report_path='pptx_reports', report_name=None
#                       ):
class SACCT_PPTX_Deck(object):
    #
    # How much can we abstract this? We can definitly define each slide type. Can we abstract/generalize the pie-charts, etc?
    # Let's keep this simpler for now. If we abstract, we'll use .yaml to define reports. .yaml is a cleaner way to define
    # report details. So we'll leacve 'ageanda': here for now, but we won't use it.
    # 
    slide_types_dict = {'title': {'f': 'self.title_slide'}, 'agenda':{'f': ''},
                        'active_cpus':{'f':'pass', 'agenda_text': 'Active CPUs and Jobs'},
                        'active_cpus_breakout':{'f':'function', 'agenda_text':'Active CPUs Breakout', 'kwargs':{'group_by':'account'}},
                        'job_topologies':{'agenda_text': 'Job Parallel Topologies'},
                        'activite_gpus':{'agenda_text': 'Active GPUs and Jobs'}, 
                        'active_gpu_breakout':{'f':'function', 'kwargs':{'group_by':'account'}}, 
                        'gpu_efficiency':{}
                                 }
                        
    slides_list_default = ['title', 'agenda', 'active_cpus', 'job_topologies']
    #
    def __init__(self, partition=None, group=None, user=None, 
                          start_dtm=None, end_dtm=None, report_len_days=None, subquery_days=7, n_cpus=None,
                          delim_sacct=None, sacct_data_path=None,
                          report_path='pptx_reports', report_name=None, slides_list=None,
                          extra_slide_types=None, cluster_name="Sherlock", report_type_description=None,
                          pptx_template='simple_crimson',
                          delete_existing_report=True, verbose=False,
                          SINFO_obj=None, SACCT_obj=None
                      ):

        '''
        Add some doc strings here...
        '''
#         # Handle some default values, too bulky to just use ={default}
#         self.slide_types_dict.update(extra_slide_types)
        #
        if slides_list is None:
            slides_list = self.slides_list_default.copy()
        slide_types = {ky: self.slide_types_dict[ky] for ky in slides_list}
        #
        # handle pptx_template with more sophistication. we will have the option to maintain a dict.
        # (or similar) of template properties, including height, width (? bc they can be extracted directly),
        #  margins, etc.
        #. if None, assume default -- no template. if not in the DB, assume it's a filename.
        if not pptx_template is None:
            if not pptx_template in pptx_template_profiles.keys():
                pptx_template_pathname = pptx_template
                self.margin_left   = 0.
                self.margin_right  = 0.
                self.margin_top    = 0.
                self.margin_bottom = 0.
            else:
                pptx_template_profile =  pptx_template_profiles.get(pptx_template)
                #
                self.margin_left   = pptx_template_profile['margin_left']
                self.margin_right  = pptx_template_profile['margin_right']
                self.margin_top    = pptx_template_profile['margin_top']
                self.margin_bottom = pptx_template_profile['margin_bottom']
                pptx_template_pathname = pptx_template_profile['pathname']
        #  
        # Collect data, compute metrics, create figures and package into a ppxt power point report.
        #. Note: nominally/usually, group= and user= should be None, but we reserve the right to run
        #. a report for a group or user within a report. Some of the metrics/plots might not make much sense --
        #  -- eg, for "CPU Hours by group" , but there are cases where this option will add value.
        #
        # get SACCT_ and SINFO_obj objects:
        if SINFO_obj is None and not partition is None:
            SINFO_obj = hpc_lib.SINFO_obj(partition=partition, sinfo_prams={'--Node':''}, Format_fields='node',
                            verbose=False, do_sinfo=True
                            )
        
        #print(f'** DEBUG: {type(start_dtm)}, {type(end_dtm)}')
        if SACCT_obj is None:
            SACCT_obj = hpc_lib.get_sacct_direct_or_hdf5(partition=partition, group=group, user=user, 
                               start_dtm=start_dtm, end_dtm=end_dtm, report_len_days=report_len_days,
                                n_cpu=n_cpus,
                                delim_sacct=delim_sacct, sacct_data_path=sacct_data_path, subquery_days=subquery_days
                                )
        #
        # It is not clear yet how much value there is to break this up into functions. Each report is a little different,
        #. so we will need to create some figures, etc. from scratch each time -- even ones that look very similar. That said,
        #  there is opportunity to reuse code, for example (pseudo-code), 
        #.  make_pie_of_cpu_hours(vals=SACCT['elapsed']*sacct['ncpus'], group_by={report_type}).
        #. On the other hand, Available CPUs/GPUs is only meaningful for a partition report.
        #
        # Partition specs:
        if not partition is None:
            # Should this move to the _Partition_ subclasse?
            n_cpus_partition = SINFO_obj.total_cpus
            n_gpus_partition = SINFO_obj.total_gpus
            n_cpu_cpus_partition = SINFO_obj.total_cpu_cpus
            n_gpu_cpus_partition = SINFO_obj.total_gpu_cpus
        else:
            n_cpus_partition = None
            n_gpus_partition = None
            n_cpu_cpus_partition = None
            n_gpu_cpus_partition = None
        #
        # report path:
        if report_path is None:
            report_path = 'pptx_reports'
        if report_name is None or report_name.replace(' ','')=='':
            # TODO: clean up the date strings. Take dates from SACCT_obj?
            str_start_dtm = str(start_dtm)
            if start_dtm is None:
                str_start_dtm = str(end_dtm - dtm.timedelta(days=report_len_days))
            report_name = f'p{str(partition).upper()}_g{str(group).upper()}_u{str(user).upper()}_{str_start_dtm}_{str(end_dtm)}.ppt'
        report_name = report_name.replace(' ', '_').replace(':', '_')
        report_pathname = os.path.join(report_path, report_name)
        img_path        = os.path.join(report_path, f'images_{report_name}')
        #
        if not os.path.isdir(img_path):
            os.makedirs(img_path)
        #
        if os.path.exists(report_pathname) and delete_existing_report:
            os.remove(report_pathname)
        #
        if verbose:
            print(f'** CPUs: {n_cpus_partition}, GPUs: {n_gpus_partition}, cup-CPUs: {n_cpu_cpus_partition}, gpu_CPUs:{n_gpu_cpus_partition}')
            print(f'** Report Path: {report_pathname}')
        #
        ####
        #
        # We should now have the data objects we need to compute metrics, make figures, create report.
        #
        # CREATE a Presentation() object:
        # yoder: adding pptx_template
        pptx_report = pptx.Presentation(pptx_template_pathname)
        #
        # shortcuts for slide width, height:
        self.slide_width  = pptx_report.slide_width.inches
        self.slide_height = pptx_report.slide_height.inches
        pptx_report.save(report_pathname)
        #
        # Don't need these as return dataclasses, since we're in a Class instance now.
        # @dataclasses.dataclass
        # class REP:
        #     sinfo: hpc_lib.SINFO_obj
        #     sacct: type(SACCT_obj)
        # #return REP(SINFO_obj, SACCT_obj)
        # REP = REP(SINFO_obj, SACCT_obj)
        #
        self.__dict__.update({ky: vl for ky, vl in locals().items() if ky not in ['self', '__class__'] } )
        #
        #######
        #t_slide = self.title_slide()
        #a_slide = self.agenda_slide()
    @property
    def slide_width_eff(self):
        return self.slide_width - (self.margin_left + self.margin_right)
    @property
    def slide_height_eff(self):
        return self.slide_height - (self.margin_top + self.margin_bottom)
    #
    def reset_report(self):
        report_pathname = self.report_pathname
        #
        if os.path.exists(report_pathname):
            os.remove(report_pathname)
        pptx_report = pptx.Presentation()
        pptx_report.save(report_pathname)
        #
        return None
    #
    def save(self, filepath=None):
        filepath = (filepath or self.report_pathname)
        self.pptx_report.save(filepath)
    #
    def main(self, verbose=False):
        '''
        Build report pages.
        '''
        verbose = verbose or self.verbose
        #
        if verbose:
            print(f'*** VERBOSE: Begin building report: {self.report_pathname}')
        #
        self.reset_report()
        t_s          = self.slide_title()

    def slide_title(self, do_save=False):
        '''
        Base class title slide.
        '''
        # TITLE SLIDE:
        prs = self.pptx_report
        #partition = self.partition
        SACCT_obj = self.SACCT_obj
        #
        slide = prs.slides.add_slide(prs.slide_layouts[0])

        slide.shapes.title.text = f"SACCT Reporting for {self.cluster_name}\
         Group: {SACCT_obj.partition}, Group: {SACCT_obj.account}, User: {SACCT_obj.user}"
        slide.placeholders[1].text = f'({str(SACCT_obj.start_date.date())} - {str(SACCT_obj.end_date.date())})'
        #
        if do_save:
            prs.save(self.report_pathname)
        return slide

    # Slides (and supporting functions) that can be easily abstracted to multiple report types  can go here:
    #
    def slide_active_cpus(self, SACCT_obj=None, SINFO_obj=None, with_trendline=True,
          cpu_jobs=True, gpu_jobs=True, plot_max=True, cpu_col='NCPUS', do_save=False):
        '''
        # TODO: is this Partition scope, or should it move to the parent/base  class?
        #
        # TODO: slide not handling CPUs vs GPUs correctly. When CPU_col is GPUs (or equivalent),
        #. use GPUs as CPU currency, etc.
        #
        # computes and plots timeseries of active CPUs. Includes all CPUs, as opposed to CPU-only jobs
        # or CPUs supporting GPU jobs.
        # @with_trendline: include a simple LSQ based trendline over the reporting period.
        '''
        #
        # First, do the computing. We'll do all the slide() things at the end.
        #
        SACCT_obj = SACCT_obj or self.SACCT_obj
        SINFO_obj = SINFO_obj or self.SINFO_obj
        img_path = self.img_path
        #
        # this is going to be a little bit spaghetti-like, but let's just split two types of reports,
        #. CPU and GPU. Note that CPU then has three sub-types: All jobs (CPU + GPU), CPU-only, GPU-only.
        #  we'll probably never run CPU analysis on GPU only jobs... but we might, in order to optimize
        #  GPU server designs.
        #
        # Since the principal purpose of this function is to make a PPTX slide, a little bit of sloppy
        #. business-rules code will just have to suffice, I think.
        #
        # For now, just set a type. If we end up with a larger variety of slice types, we'll so something
        #. more sophisticated here. Note that this will only handle the cosmetic matters. The actual
        #. selection of the GPUs col, for analysis, is achieved by setting cpu_col='GPUs'. We might
        #. hack that here...
        cpu_type = 'cpu'
        cpu_str = 'CPU'
        if cpu_col.lower().startswith('ngpu'):
            # allow flexibility here, and for this col to be more of a "cpu type" switch, rather than col-name.
            cpu_type = 'gpu'
            # cpu_col='GPUs'.  # do we want to force this? we're calling it a _col, so allow it to be defined here.
            # but let's force cpu_job= and gpu_jobs=
            cpu_jobs = False
            gpu_jobs = True
            cpu_str = 'GPU'
        #
        n_cpus_total = None
        if not SINFO_obj is None and plot_max:
            n_cpu_cpus_max = 0
            n_gpu_cpus_max = 0
            if cpu_type == 'cpu':
                if cpu_jobs:
                    n_cpu_cpus_max = SINFO_obj.total_cpu_cpus
                if gpu_jobs:
                    n_gpu_cpus_max = SINFO_obj.total_gpu_cpus
                n_cpus_total = n_cpu_cpus_max + n_gpu_cpus_max
                #
            if cpu_type == 'gpu':
                n_cpus_total = SINFO_obj.total_gpus

        # returns a dataclass object
        # filter report for gpu/cpu with @jobs_summary paramenter:
        js = SACCT_obj.jobs_summary
        # my brain is fried; let's just game out this index, then apply logic.
        #ix_cpu_gpu = numpy.logical_or(numpy.logical_and(ds['NGPUs']>0, gpu_jobs), numpy.logical_and(ds['NGPUs']==0, cpu_jobs))
        ix_gpu = numpy.logical_and(js['NGPUs']>0,  numpy.array([gpu_jobs for _ in js]) )    # these are GPU jobs AND we include GPU jobs
        ix_cpu = numpy.logical_and(js['NGPUs']==0, numpy.array([cpu_jobs for _ in js]))    # these are CPU jobs AND we include CPU jobs
        js = js[numpy.logical_or(ix_gpu, ix_cpu)]
        #
 #       rep_cpu_lc = SACCT_obj.report_activecpus_jobs_layercake_and_CDFs(group_by='Partition',
 #        trendline=with_trendline, cpu_max=(n_cpus_max + n_gpus_max))
        rep_cpu_lc = SACCT_obj.report_activecpus_jobs_layercake_and_CDFs(group_by='Partition',
             trendline=with_trendline, cpu_max=n_cpus_total, jobs_summary=js,
             cpu_col=cpu_col, cpu_lbl_str=f'{cpu_str.upper()}s')

        #
        # plot total CPUs in partition. Also, subtract CPUs associated with GPUs. For now, this is just
        #. something we know. we will need to work harder to get it from data.
        fg = rep_cpu_lc.fig
        if cpu_jobs and gpu_jobs:
            jobs_str = "CPU and GPU jobs"
        if cpu_jobs and not gpu_jobs:
            jobs_str = "CPU-only jobs"
        if gpu_jobs and not cpu_jobs:
            jobs_str = "GPU jobs"
        fg.suptitle(f'Active Jobs and {cpu_str.upper()}s: {jobs_str}', size=16)

        ax = fg.axes[0]
        ln = ax.lines[0]
        x_max_cpus = numpy.array([ax.lines[0].get_xdata()[0], ax.lines[0].get_xdata()[-1]])
        #
        # max CPUs: Only meaningful if there is some sort of dedicated partition.
        if not SINFO_obj is None and plot_max and (not n_cpus_total is None):
            #n_cpus_max = 0
            #n_gpus_max = 0    # gpu-cpus, not number of GPUs...
            ax.plot( x_max_cpus, numpy.ones(2)*n_cpus_total, ls='--', lw=3., color='m',
                  label=f'{cpu_str.upper()}s')
            # if cpu_jobs:
            #     #n_cpus_max = SINFO_obj.total_cpu_cpus
            #     ax.plot( x_max_cpus, numpy.ones(2)*n_cpus_total, ls='--', lw=3.,
            #     color='m', label='CPUs')
            # if gpu_jobs:
            #     #n_gpus_max = SINFO_obj.total_gpu_cpus
            #     x_max_cpus = numpy.array([ax.lines[0].get_xdata()[0], ax.lines[0].get_xdata()[-1]])
            #     ax.plot( x_max_cpus, numpy.ones(2)*(n_cpus_total), ls='--', lw=3.,
            #         color='r', label='+GPUs') 
        #
        ax.legend(loc='upper left')
        img_filepath = os.path.join(img_path, f'active_{cpu_str}_quant.jpg')
        fg.savefig(img_filepath)
        #
        # Now do the slide...
        prs = self.pptx_report
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        #slide = prs.slides.add_slide(prs.slide_layouts[8])
        #
        title_slide = slide.shapes.title
        #slide.shapes.title.text = f"{partition.upper()} Active CPUs and Jobs\n(jobs_str)"
        title_slide.text = f"Active {cpu_str}s and Jobs, {jobs_str}, {self.cluster_name}.{SACCT_obj.partition} Partition"
        #
        # figure:
        margin_top  = self.margin_top + .25
        margin_left = self.margin_left + .35
        #
        left_text = pptx.util.Inches(margin_left)
        top_text  = pptx.util.Inches(margin_top + .15*self.slide_height_eff)
        width_text = pptx.util.Inches(.4* self.slide_width_eff)
        height_text = pptx.util.Inches(self.slide_height_eff - .5)
        #
        left_pic  = left_text + width_text + pptx.util.Inches(.1)
        width_pic = pptx.util.Inches(self.slide_width - .25) - left_pic
        top_pic = top_text
        height_pic = pptx.util.Inches(self.slide_height - .5) - top_pic
        #
        #left = pptx.util.Inches(4)
        #top = pptx.util.Inches(2)
        #height = pptx.util.Inches(4.75)
        pic = slide.shapes.add_picture(img_filepath, left_pic, top_pic, height=height_pic, width=width_pic)
        #
        bullets_text   = slide.shapes.placeholders[1]
        bullets_text.left    = left_text
        bullets_text.width   = width_text
        bullets_text.top     = top_text
        bullets_text.height  = height_text
        #
        tf = bullets_text.text_frame
        font_pt=pptx.util.Pt(18)
        #
        p = tf.add_paragraph()
        p.text = f"Top: Time number of active/reserved {cpu_str}s and jobs (time series)"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        #
        p = tf.add_paragraph()
        p.text = f"Bottom: Cumulative distribution of active/reserved {cpu_str}s"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        #
        #print(f'** *** DEBUG: {n_cpus_total}')
        
        if not n_cpus_total is None:
            p = tf.add_paragraph()
            p.text = f"Quantiles ({(n_cpus_total):,} total {cpu_str}): "
            p.alignment = PP_ALIGN.LEFT
            p.level = 0
            #
        # NOTE: We'e asking for errors/exceptions when n_cpus_total is not defined, but maybe
        #. fix it later. Right now, this is in a partition-specific class (except we moved it...)
        for k, (q,Q) in enumerate(rep_cpu_lc.Qs_cpus[::-1]):
            p = tf.add_paragraph()
            if n_cpus_total is not None:
                p.text = f"{int(100*q)}th: {Q:,.1f} {cpu_str} ({100*(Q/n_cpus_total):.2f}%)"
            else:
                p.text = f"{int(100*q)}th: {Q:,.1f} {cpu_str}"
            p.alignment = PP_ALIGN.LEFT
            p.level = 1
        #p = tf.add_paragraph()
        #p.text = f"90th pctl, CPUS: {rep_cpu_CPU_jobs.qs_cpus[-1]:,.2f}/{n_cpus_only_serc:,} ({100*(rep_cpu_CPU_jobs.qs_cpus[-1]/n_cpus_only_serc):.2f}%)"
        #p.alignment = PP_ALIGN.LEFT
        #p.level = 0

        if with_trendline:
            p = tf.add_paragraph()
            p.text = f"6 month trend: {'+' if rep_cpu_lc.trend_cpus >=0 else '-'} {rep_cpu_lc.trend_cpus:.2f} cpus/day"
            p.alignment = PP_ALIGN.LEFT
            p.level = 0

        for p in tf.paragraphs[1:]:
            p.runs[0].font.size = font_pt

        if do_save:
            prs.save(report_pathname)

        return rep_cpu_lc
    #
    def fig_gpus_util_tot_cdfs(self, SACCT_obj=None, SINFO_obj=None, nbins=25, fig_fname=None, verbose=False):
        '''
        # stack of two gpu_util_tot, gpu_util-per-gpu figures (gpu_util_tot, gpu_util_tot/ngpus). 
        # In principle, this could be
        #. abstracted to take a vram_ col as a parameter. However, it really only works well to normalize
        #. the vram_tot, otherwise we have to guess the configuration -- how many tasks, gpus-per-task, etc.
        '''
        #
        # TODO: Currently, this completely does not work. I get all 0% for utilization
        verbose = verbose or self.verbose
        #report_type_description = report_type_description or self.report_type_description
        #
        SACCT_obj = SACCT_obj or self.SACCT_obj
        SINFO_obj = SINFO_obj or self.SINFO_obj
        #
        if fig_fname is None:
            fig_fname = f'gpu_util_tot_CDFs.jpg'
        img_path = self.img_path
        cdfs_pathname = os.path.join(img_path, fig_fname)
        #
        xx = SACCT_obj.GPU_efficiency(SINFO_obj=SINFO_obj, do_mem_tot=True)
        fg = plt.figure(figsize=(7,10))
        #
        ax1 = fg.add_subplot(2,1,1)
        ax2 = fg.add_subplot(2,1,2)
        #
        ax = ax1
        ax.set_title('GPU Utilization, total', size=16)
        hh = ax.hist(xx['gpuutil_tot'], bins=nbins, weights=xx['Elapsed'],
                      cumulative=True, histtype='step', lw=3, density=True)
        q_steps_tot = plot_CDF_quantiles(hh=hh, ax=ax, ls='-')
        # returns [[q,x,y], ]]
        #x_steps_tot_per = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax.legend(loc=0)
        #
        ax = ax2
        ax.set_title('GPU Utilization, per-GPU', size=16)
        # can this just be 'gpuutil_ave' ? No. I believe _tot/ngpus is the only way to consistently 
        #. normalize by gpu (ie, --ntasks=1 --gpus=8 and --ntasks=8 --gpus=8) will give the same value
        #. for x/ngpus.
        hh = ax.hist(xx['gpuutil_tot']/xx['NGPUs'], bins=nbins, weights=xx['Elapsed']*xx['NGPUs'],
                      cumulative=True, histtype='step', lw=3, density=True)
        q_steps_tot_per = plot_CDF_quantiles(hh, ax=ax, ls='-')
        #x_steps_util_tot = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax.legend(loc=0)
        #
        for ax in (ax1, ax2):
            ax.grid()
        fg.savefig(cdfs_pathname)
        #
        # We might want to capture all the data for output (GPU_eff array (xx), q_steps and x_steps outputs, etc.
        #. but for now, keep it simple.
        @dataclasses.dataclass
        class REP:
            fig_path: str
            fig: plt.figure
            efficiencies: numpy.ndarray
            quantiles_tot: numpy.ndarray
            quantiles_tot_per: numpy.ndarray
        #return fg
        return REP(cdfs_pathname, fg, xx, q_steps_tot, q_steps_tot_per)
    #
    def fig_gpus_vram_tot_cdfs(self, SACCT_obj=None, SINFO_obj=None, nbins=25, fig_fname=None, verbose=False):
        '''
        # stack of two vram_tot, vram-per-gpu figures (vram_tot, vram_tot/ngpus). In principle, this could be
        #. abstracted to take a vram_ col as a parameter. However, it really only works well to normalize
        #. the vram_tot, otherwise we have to guess the configuration -- how many tasks, gpus-per-task, etc.
        '''
        #
        verbose = verbose or self.verbose
        #report_type_description = report_type_description or self.report_type_description
        #
        SACCT_obj = SACCT_obj or self.SACCT_obj
        SINFO_obj = SINFO_obj or self.SINFO_obj
        #
        if fig_fname is None:
            fig_fname = f'gpu_vram_tot_CDFs.jpg'
        img_path = self.img_path
        cdfs_pathname = os.path.join(img_path, fig_fname)
        #
        xx = SACCT_obj.GPU_efficiency(SINFO_obj=SINFO_obj, do_mem_max=True, do_mem_tot=True)
        fg = plt.figure(figsize=(7,10))
        #
        ax1 = fg.add_subplot(2,1,1)
        ax2 = fg.add_subplot(2,1,2)
        ax = ax1
        ax.set_title('GPUmem, Total', size=16)
        hh = ax.hist(xx['gpumem_tot']/hpc_lib.GB, bins=nbins, weights=xx['Elapsed'],
                      cumulative=True, histtype='step', lw=3, density=True)
        #
        # returns [[q,x,y], ]]
        # so, [[q, val, q_approx]] , bc. we "snap" to the CDF.
        q_steps_fig0 = plot_CDF_quantiles(hh, ax=ax, ls='-')  
        x_steps_fig0 = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax1.legend(loc=0)
        #
        ax = ax2
        ax.set_title('GPUmem, total per-GPU', size=16)
        hh = ax.hist(xx['gpumem_tot']/(xx['NGPUs']*hpc_lib.GB), bins=nbins, weights=xx['Elapsed']*xx['NGPUs'],
                      cumulative=True, histtype='step', lw=3, density=True)
        q_steps_fig1 = plot_CDF_quantiles(hh, ax=ax, ls='-')
        x_steps_fig1 = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax.legend(loc=0)
        #
        for ax in (ax1, ax2):
            ax.grid()
        fg.savefig(cdfs_pathname)
        #
        # We might want to capture all the data for output (GPU_eff array (xx), q_steps and x_steps outputs, etc.
        #. but for now, keep it simple.
        @dataclasses.dataclass
        class REP:
            fig_path: str
            fig: plt.figure
            quantiles_tot: numpy.ndarray
            quantiles_tot_per: numpy.ndarray
            x_steps_tot: numpy.ndarray
            x_steps_tot_per: numpy.ndarray
        #return fg
        return REP(cdfs_pathname, fg, q_steps_fig0, q_steps_fig1, x_steps_fig0, x_steps_fig1)

    def fig_gpus_2x2_vram_cdfs(self, SACCT_obj=None, SINFO_obj=None, fig_fname=None, verbose=False):
        '''
        # Original, 2 x 2 figure of vRAM_max, vRAM_max_per_gpu, vRAM_tot, vRAM_tot_per_gpu
        # This works, but the vram_max-per-gpu figure is (often?) wonky, so let's split it to two figures,
        #  two slides:
        #   1) vram_max, vram_tot (this slide)
        #.  2) vram_tot_-per-gpu, gpu_util
        '''
        verbose = verbose or self.verbose
        #report_type_description = report_type_description or self.report_type_description
        #
        SACCT_obj = SACCT_obj or self.SACCT_obj
        SINFO_obj = SINFO_obj or self.SINFO_obj
        #
        if fig_fname is None:
            fig_fname = f'gpu_vram_max_total_CDFs.jpg'
        img_path = self.img_path
        cdfs_pathname = os.path.join(img_path, fig_fname)
        #
        xx = SACCT_obj.GPU_efficiency(SINFO_obj=SINFO_obj, do_mem_max=True, do_mem_tot=True)
        #
        fg = plt.figure(figsize=(14,10))
        #
        ax1 = fg.add_subplot(2,2,1)
        ax2 = fg.add_subplot(2,2,2)
        ax3 = fg.add_subplot(2,2,3)
        ax4 = fg.add_subplot(2,2,4)
        #
        ax = ax1
        ax.set_title('GPUmem_max', size=16)
        hh = ax.hist(xx['gpumem_max']/hpc_lib.GB, bins=25, weights=xx['Elapsed']*xx['NGPUs'],
                      cumulative=True, histtype='step', lw=3, density=True)
        #
        # returns [[q,x,y], ]]
        # so, [[q, val, q_approx]] , bc. we "snap" to the CDF.
        q_steps_max = plot_CDF_quantiles(hh, ax=ax, ls='-')  
        x_steps_max = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax1.legend(loc=0)
        #
        #print('** DEBUG dtype: ', xx.dtype.names)
        ax = ax2
        ax.set_title('GPUmem_tot', size=16)
        hh = ax.hist(xx['gpumem_tot']/hpc_lib.GB, bins=25, weights=xx['Elapsed']*xx['NGPUs'],
                      cumulative=True, histtype='step', lw=3, density=True)
        q_steps_tot = plot_CDF_quantiles(hh, ax=ax, ls='-')
        x_steps_tot = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax.legend(loc=0)
        #
        ax = ax3
        # The correct per-gpu normalization shoule be x * ntasks/ngpus . Each task is evaluated separately,
        #. whithin a task, multiple GPUs are treated as one device.
        ax.set_title('GPUmem_max-per-GPU', size=16)
        ngpus  = xx['NGPUs']
        ntasks = xx['NTasks']
        hh = ax.hist(xx['gpumem_max']*(xx['NTasks'])/(ngpus*hpc_lib.GB), bins=25, weights=xx['Elapsed']*xx['NGPUs'],
                      cumulative=True, histtype='step', lw=3, density=True)
        q_steps_max_per = plot_CDF_quantiles(hh=hh, ax=ax, ls='-')
        x_steps_max_per = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax.legend(loc=0)

        ax = ax4
        ax.set_title('GPUmem_tot-per-GPU', size=16)
        ngpus = xx['NGPUs']
        hh = ax.hist(xx['gpumem_tot']/(ngpus*hpc_lib.GB), bins=25, weights=xx['Elapsed']*xx['NGPUs'],
                      cumulative=True, histtype='step', lw=3, density=True)
        q_steps_tot_per = plot_CDF_quantiles(hh=hh, ax=ax, ls='-')
        x_steps_tot_per = plot_CDF_xsteps(hh=hh, ax=ax, ls='--')
        ax.legend(loc=0)

        for ax in (ax1, ax2, ax3, ax4):
            #ax.plot([hh[0][0], hh[0][-1]], numpy.ones(2)*hh[1][1], color='r', ls='--', lw='3')
            ax.grid()
        fg.savefig(cdfs_pathname)
        #
        # We might want to capture all the data for output (GPU_eff array (xx), q_steps and x_steps outputs, etc.
        #. but for now, keep it simple.
        @dataclasses.dataclass
        class REP:
            fig_path: str
            fig: plt.figure
            quantiles_max: numpy.ndarray
            quantiles_tot: numpy.ndarray
            quantiles_tot_per: numpy.ndarray
            
        #
        #return fg
        return REP(cdfs_pathname, fg, q_steps_max, q_steps_tot, q_steps_tot_per)
    #
    def slide_gpus_util_cdfs(self, SACCT_obj=None, SINFO_obj=None, use_existing_fig=False,
        nbins=25, fig_fname=None, verbose=False):
        # 
        '''
        # create slide for gpus UTIL CDFs
        # NOTE: Originally, this was developed as a 2x2 plot with vmem_max, vmem_tot, and normalized 
        #. per-gpu quantiteis. _max is difficult to normalize, so we skip it and just to a 2x1 of
        #  vmem_tot, vmem_tot/ngpus.
        #
        '''
        #
        #if fig_fname is None or (not os.path.exists(fig_fname) or not_use_existing_fig):
        #fig_rep = self.fig_gpus_vram_cdfs(SACCT_obj=SACCT_obj, SINFO_obj=SINFO_obj, fig_fname=fig_fname)
        fig_rep = self.fig_gpus_util_tot_cdfs(SACCT_obj=SACCT_obj, SINFO_obj=SINFO_obj, 
            nbins=nbins, fig_fname=fig_fname)
        figpath = fig_rep.fig_path
        #Qs_max = fig_rep.quantiles_max
        Qs_tot = fig_rep.quantiles_tot
        Qs_tot_per = fig_rep.quantiles_tot_per
        #
        # removed from this slide...
        #Qs_tot_per = fig_rep.quantiles_tot_per
        #
        prs = self.pptx_report
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        #slide = prs.slides.add_slide(prs.slide_layouts[8])

        slide_title = slide.shapes.title
        slide_title.text = f"GPU Utilization Efficiency"
        slide_title.alignment = PP_ALIGN.LEFT
        slide_title.vertical_anchor = MSO_VERTICAL_ANCHOR.TOP
        slide_title.left  = pptx.util.Inches(.5 + self.margin_left + .1)
        slide_title.top   = pptx.util.Inches(self.margin_top + .25)
        slide_title.width = int(slide.shapes.title.width * .5)
        slide_title.height = Inches(.15 * self.slide_height_eff)
        #
        # text position:
        left_text   = slide_title.left
        width_text  = pptx.util.Inches(.5 * self.slide_width_eff)
        top_text    = slide_title.top + slide_title.height + pptx.util.Inches(.1)
        #top_text    = pptx.util.Inches(.15 * self.slide_height_eff + self.margin_top)
        height_text = pptx.util.Inches(self.slide_height_eff - .1) - top_text
        #
        for pp in slide.shapes.placeholders[0].text_frame.paragraphs:
            #slide.shapes.placeholders[0].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
            pp.alignment = PP_ALIGN.LEFT
        #
        # figure position:
        left_pic  = left_text + width_text + .1
        width_pic = pptx.util.Inches(self.slide_width - self.margin_right) - left_pic
        top_pic = pptx.util.Inches(self.margin_top + .1)
        height_pic = pptx.util.Inches(self.slide_height_eff - .5)
        pic = slide.shapes.add_picture(figpath, left_pic, top_pic, width=width_pic, height=height_pic)
        # 
        bullets_text        = slide.shapes.placeholders[1]
        bullets_text.left   = left_text
        bullets_text.width  = width_text
        bullets_text.top    = top_text
        bullets_text.height = height_text
        #
        tf = bullets_text.text_frame

        k_max=5
        font_pt=pptx.util.Pt(14)
        #p = tf.add_paragraph()
        p = tf.paragraphs[0]
        #
        # Quantiles:
        p.text = f"GPU Utilization (over all devices):"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.font.bold = True
        #
        # print quantiles a bullet points:
        Qs = Qs_tot
        n_max = 4
        for j, (q,x,y) in enumerate(Qs[::-1]):
            if j>=n_max:
                break
            #print('** **: ', x,q)
            p = tf.add_paragraph()
            p.text = f'q{int(q*100)}: {x:,.2f} %'
            p.alignment = PP_ALIGN.LEFT
            p.level = 1
        #
        #####
        p = tf.add_paragraph()
        p.text = f"GPU Utilization, per-GPU:"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.font.bold = True
        #
        # p = tf.add_paragraph()
        # p.text = f'Total vRAM, for all tasks'
        # p.alignment = PP_ALIGN.LEFT
        # p.level = 1
        #
        ####
        Qs = Qs_tot_per
        n_max = 4
        #for j, (x,q) in enumerate(zip(Qs[::-1],qs[::-1])):
        for j, (q,x,y) in enumerate(Qs[::-1]):
            if j>=n_max:
                break
            #print('** **: ', x,q)
            #k = numpy.searchsorted(X,x)
            p = tf.add_paragraph()
            p.text = f'q{int(q*100)}: {x:,.2f} %'
            p.alignment = PP_ALIGN.LEFT
            p.level = 1
        #
    #
    def slide_gpus_vram_cdfs(self, SACCT_obj=None, SINFO_obj=None, use_existing_fig=False, fig_fname=None,
             nbins=25, verbose=False):
        # 
        '''
        # create slide for gpus vRAM CDFs
        # NOTE: Originally, this was developed as a 2x2 plot with vmem_max, vmem_tot, and normalized 
        #. per-gpu quantiteis. _max is difficult to normalize, so we skip it and just to a 2x1 of
        #  vmem_tot, vmem_tot/ngpus.
        #
        '''
        #
        #if fig_fname is None or (not os.path.exists(fig_fname) or not_use_existing_fig):
        #fig_rep = self.fig_gpus_vram_cdfs(SACCT_obj=SACCT_obj, SINFO_obj=SINFO_obj, fig_fname=fig_fname)
        fig_rep = self.fig_gpus_vram_tot_cdfs(SACCT_obj=SACCT_obj, SINFO_obj=SINFO_obj, 
            nbins=nbins, fig_fname=fig_fname)
        figpath = fig_rep.fig_path
        #Qs_max = fig_rep.quantiles_max
        Qs_tot = fig_rep.quantiles_tot
        Qs_tot_per = fig_rep.quantiles_tot_per
        #
        # removed from this slide...
        #Qs_tot_per = fig_rep.quantiles_tot_per
        #
        prs = self.pptx_report
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        #slide = prs.slides.add_slide(prs.slide_layouts[8])

        slide_title = slide.shapes.title
        slide_title.text = f"GPU vRAM Memory Use"
        slide_title.alignment = PP_ALIGN.LEFT
        slide_title.vertical_anchor = MSO_VERTICAL_ANCHOR.TOP
        slide_title.left  = pptx.util.Inches(.5 + self.margin_left + .1)
        slide_title.top   = pptx.util.Inches(self.margin_top + .25)
        slide_title.width = int(slide.shapes.title.width * .5)
        slide_title.height = Inches(.15 * self.slide_height_eff)
        #
        # text position:
        left_text   = slide_title.left
        width_text  = pptx.util.Inches(.5 * self.slide_width_eff)
        top_text    = slide_title.top + slide_title.height + pptx.util.Inches(.1)
        #top_text    = pptx.util.Inches(.15 * self.slide_height_eff + self.margin_top)
        height_text = pptx.util.Inches(self.slide_height_eff - .1) - top_text
        #
        for pp in slide.shapes.placeholders[0].text_frame.paragraphs:
            #slide.shapes.placeholders[0].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
            pp.alignment = PP_ALIGN.LEFT
        #
        # figure position:
        left_pic  = left_text + width_text + .1
        width_pic = pptx.util.Inches(self.slide_width - self.margin_right) - left_pic
        top_pic = pptx.util.Inches(self.margin_top + .1)
        height_pic = pptx.util.Inches(self.slide_height_eff - .5)
        pic = slide.shapes.add_picture(figpath, left_pic, top_pic, width=width_pic, height=height_pic)
        #
        # use remove, insert to move the pie charts image to the back.
        # this works, but triggers "PowerPoint must repair this... message and action."
        # slide.shapes._spTree.remove(pic._element)
        # slide.shapes._spTree.insert(2, pic._element)
        #
        # text/bullets:
        #bullets_text = slide.shapes.add_textbox(left=pptx.util.Inches(.5), top=top, width=pptx.util.Inches(2.5),
        #                                   height=pptx.util.Inches(5))
        bullets_text        = slide.shapes.placeholders[1]
        bullets_text.left   = left_text
        bullets_text.width  = width_text
        bullets_text.top    = top_text
        bullets_text.height = height_text
        #
        tf = bullets_text.text_frame

        k_max=5
        font_pt=pptx.util.Pt(14)
        #p = tf.add_paragraph()
        p = tf.paragraphs[0]
        #
        # Quantiles:
        p.text = f"vRAM total (over all devices):"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.font.bold = True
        #
        # p = tf.add_paragraph()
        # p.text = f'Max over all tasks'
        # p.alignment = PP_ALIGN.LEFT
        # p.level = 1
        # #
        # p = tf.add_paragraph()
        # p.text = f'Multiple GPUs in a task treated as one device'
        # p.alignment = PP_ALIGN.LEFT
        # p.level = 1
        #
        # print quantiles a bullet points:
        Qs = Qs_tot
        n_max = 4
        #for j, (x,q) in enumerate(zip(Qs[::-1],qs[::-1])):
        for j, (q,x,y) in enumerate(Qs[::-1]):
            if j>=n_max:
                break
            #print('** **: ', x,q)
            p = tf.add_paragraph()
            p.text = f'q{int(q*100)}: {x:,.2f} GB'
            p.alignment = PP_ALIGN.LEFT
            p.level = 1
        #
        #####
        p = tf.add_paragraph()
        p.text = f"vRAM, per-GPU:"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.font.bold = True
        #
        # p = tf.add_paragraph()
        # p.text = f'Total vRAM, for all tasks'
        # p.alignment = PP_ALIGN.LEFT
        # p.level = 1
        #
        ####
        Qs = Qs_tot_per
        n_max = 4
        #for j, (x,q) in enumerate(zip(Qs[::-1],qs[::-1])):
        for j, (q,x,y) in enumerate(Qs[::-1]):
            if j>=n_max:
                break
            #print('** **: ', x,q)
            #k = numpy.searchsorted(X,x)
            p = tf.add_paragraph()
            p.text = f'q{int(q*100)}: {x:,.2f} GB'
            p.alignment = PP_ALIGN.LEFT
            p.level = 1
        #
        #####
        # p.text = f"vRAM-tot per GPU:"
        # p.alignment = PP_ALIGN.LEFT
        # p.level = 0
        # p.font.bold = True
        # #
        # Qs = Qs_tot_per
        # n_max = 4
        # #for j, (x,q) in enumerate(zip(Qs[::-1],qs[::-1])):
        # for j, (q,x,y) in enumerate(Qs_max[::-1]):
        #     if j>=n_max:
        #         break
        #     print('** **: ', x,q)
        #     #k = numpy.searchsorted(X,x)
        #     #y = ((x-X[k-1])*Y[k-1] + (X[k]-x)*Y[k])/(X[k] - X[k-1])
        #     #ax2.plot([x,x,0], numpy.array([0.,y,y])/NORM, label=f'q{int(q*100)}: {x:,.2f}')
        #     p = tf.add_paragraph()
        #     p.text = f'q{int(q*100)}: {x:,.2f} GB'
        #     p.alignment = PP_ALIGN.LEFT
        #     p.level = 1            
        # # for p in tf.paragraphs[1:]:
        # #     p.runs[0].font.size = font_pt
        # # if do_save:
        # #     self.save()

                             
    def slide_cpus_pie_and_cdf(self, SACCT_obj=None, SINFO_obj=None,
         group_by='Account', cpus_col='NCPUS', group_data=None, sum_data=None, fig_fname=None,
         verbose=False, do_save=False):
         #, report_type_description=None): 
        '''
        # TODO: this function, at least the compute part, can probably be abstracted into
        #. the parent Class(), with group_by and one or two other prams.
        # Most active groups (presumably in a partition)
        # pie chart and CDF.
        # @ SACCT_obj, SINFO_obj: SACCT_ and SINFO_obj objects.
        # @group_by, @cpus_col [str]: cheap way to specify group_by or cpus col.
            Use these cols (by label) to compute figures.
        # @fig_name: override defautl figure naming convention (might be useful or necessary
        #.  if we abstract.)
        # @group_data, @sum_data: override the data columns the hard way. Provide explicit data, eg.
        # group_data = my_SACCT_obj['Elapsed']*my_SACCT_obj['NCPUS']*24.
        '''
        verbose = verbose or self.verbose
        #report_type_description = report_type_description or self.report_type_description
        #
        # Some string handling:
        cpu_str = "CPU"
        if cpus_col.lower().startswith('ngpu'):
            cpu_str = 'GPU'
        #
        #
        SACCT_obj = SACCT_obj or self.SACCT_obj
        SINFO_obj = SINFO_obj or self.SINFO_obj
        #
        if group_by is None and not group_data is None:
            group_by = 'group'
        if group_by is None and group_data is None:
            group_by = 'Account'
        #
        if sum_data is None:
            sum_data = SACCT_obj['Elapsed']*SACCT_obj[cpus_col]*24.
        if group_data is None:
            group_data = SACCT_obj[group_by]
        #
        if fig_fname is None:
            fig_fname = f'active_pie_and_cdf_by_{cpus_col}_{group_by}.jpg'
        img_path = self.img_path
        ###
        ### Compute main bits first:
        # NOTE: Raw SACCT time elapsed data in days...
        pi_cpuh = hpc_lib.get_pie_slices(sum_data=sum_data, slice_data=group_data)
        pi_cpuh_lbls = pi_cpuh['name'].astype(str)
        pi_cpuh_vls  = pi_cpuh['value'].astype(str)

        fg = plt.figure(figsize=(8,16))
        ax1 = fg.add_subplot(2,1,1)
        ax2 = fg.add_subplot(2,1,2)
        #
        ix_picpuh = numpy.argsort(pi_cpuh['value'])
        X = pi_cpuh['value'][ix_picpuh]
        Y = numpy.arange(1, len(X)+1)
        #
        # TODO: enable normalization (report pct, not raw numbers). Enable count or pct? both? either?
        NORM = 1.
        NORM = float(Y[-1])
        y_lbl = 'Percentile'
        if NORM == 1.0:
            y_lbl = 'Count'
        #
        ax1.pie(pi_cpuh['value'], labels=pi_cpuh_lbls)
        ax2.plot(X, Y/NORM, ls='-', marker='.', lw=3)
        #
        qs = [.5, .75, .9,.95]
        Qs = numpy.quantile(X,qs)
        #
        for x,q in zip(Qs,qs):
            k = numpy.searchsorted(X,x)
            y = ((x-X[k-1])*Y[k-1] + (X[k]-x)*Y[k])/(X[k] - X[k-1])
            ax2.plot([x,x,0], numpy.array([0.,y,y])/NORM, label=f'q{int(q*100)}: {x:,.2f}', lw=3)
        #for (x,y),nm in zip([q_50, q_90], ['q50', 'q90']):
        #    ax2.plot([x,x,0], numpy.array([0,y,y])/NORM, label=f'{nm}:{x:.2f}')
        #
        ax2.grid()
        ax2.set_xlabel(f'{cpu_str} hours, per-{group_by or "group"}', size=16)
        ax2.set_ylabel(y_lbl, size=16)
        ax2.legend(loc=0)
        #
        # if we abstract, we'll need to handle the naming convention:
        fg_path_group_cpuh_pie_and_cdf = os.path.join(img_path, fig_fname)
        fg.savefig(fg_path_group_cpuh_pie_and_cdf)
        #
        if verbose:
            print('** ', X[-2:])
            print('** mean,median: ', numpy.mean(pi_cpuh['value']), numpy.median(pi_cpuh['value']))
            print('** quantiles [.5, .9, .99])', numpy.quantile(pi_cpuh['value'], [.5, .9, .99]))
            print('** ', numpy.array(sorted(pi_cpuh['value']))[-5:])
        #
        ###
        # Make the slide:
        #
        prs = self.pptx_report
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        #slide = prs.slides.add_slide(prs.slide_layouts[8])

        slide.shapes.title.text = f"Most Active\nby {group_by}: {cpus_col}"
        #slide.shapes.title.alignment = PP_ALIGN.LEFT
        for pp in slide.shapes.placeholders[0].text_frame.paragraphs:
            #slide.shapes.placeholders[0].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
            pp.alignment = PP_ALIGN.LEFT
        #
        # figure and text positions:
        #
        left_text   = pptx.util.Inches(.5+self.margin_left)
        width_text  = pptx.util.Inches(.5 * self.slide_width_eff)
        top_text    = pptx.util.Inches(.15 * self.slide_height_eff + self.margin_top)
        height_text = pptx.util.Inches(self.slide_height_eff- self.margin_bottom - .1) - top_text 
        #
        left_pic    = left_text + width_text + pptx.util.Inches(.1)
        #width_pic   = pptx.util.Inches(self.slide_width_eff) - width_text - left_pic
        width_pic   = pptx.util.Inches(.9*self.slide_width_eff - .25) - (left_text + width_text)
        top_pic     = pptx.util.Inches(self.margin_top + .25)
        height_pic  = pptx.util.Inches(.9*self.slide_height_eff - .25)    # .25 margin top, bottom
        #
        # original (Replaced by above relatvie mesurements):
        # left = pptx.util.Inches(6.)
        # top = pptx.util.Inches(2)
        # top_pic = pptx.util.Inches(.25)
        # height = pptx.util.Inches(4)
        # height_pic = pptx.util.Inches(7)
        #pic = slide.shapes.add_picture(fg_path_group_cpuh_pie_and_cdf, left, top_pic, height=height_pic)
        pic = slide.shapes.add_picture(fg_path_group_cpuh_pie_and_cdf, left_pic, top_pic,
         height=height_pic, width=width_pic)
        # 
        # use remove, insert to move the pie charts image to the back.
        # this works, but triggers "PowerPoint must repair this... message and action."
        # slide.shapes._spTree.remove(pic._element)
        # slide.shapes._spTree.insert(2, pic._element)
        #
        # text/bullets:
        #bullets_text = slide.shapes.add_textbox(left=pptx.util.Inches(.5), top=top, width=pptx.util.Inches(2.5),
        #                                   height=pptx.util.Inches(5))
        bullets_text = slide.shapes.placeholders[1]
        bullets_text.left   = left_text
        bullets_text.width  = width_text
        bullets_text.top    = top_text
        bullets_text.height = height_text
        # bullets_text.left=pptx.util.Inches(.5)
        # bullets_text.width=pptx.util.Inches(4.5)
        # bullets_text.top=top
        #
        tf = bullets_text.text_frame

        k_max=5
        font_pt=pptx.util.Pt(16)
        #p = tf.add_paragraph()
        p = tf.paragraphs[0]
        p.text = f"Top {k_max} active {group_by}s"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.font.bold = True
        #p.bullet.type = pptx.enum.text.MSO_BULLET_SYMBOL_NONE

        ix_cpuh = numpy.argsort(pi_cpuh['value'])[::-1]
        total_cpuh = numpy.sum(pi_cpuh['value'])
        for k, (cpuh,nm) in enumerate(zip(pi_cpuh['value'][ix_cpuh],pi_cpuh['name'][ix_cpuh])):
            if hasattr(nm, 'decode'):
                nm = nm.decode()
            print(f'**[{k}] {nm}: {cpuh}')
            if k>=k_max: break
            #
            p = tf.add_paragraph()
            p.text = f"{nm}: {cpuh:,.2f} {cpu_str}-hrs ({100.*cpuh/total_cpuh:.2f}%)"
            p.alignment = PP_ALIGN.LEFT
            p.level = 1

        # Quantiles:
        p.text = f"Quantiles:"
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.font.bold = True
        #
        n_max = 4
        for j, (x,q) in enumerate(zip(Qs[::-1],qs[::-1])):
            if j>=n_max:
                break
            print('** **: ', x,q)
            k = numpy.searchsorted(X,x)
            y = ((x-X[k-1])*Y[k-1] + (X[k]-x)*Y[k])/(X[k] - X[k-1])
            #ax2.plot([x,x,0], numpy.array([0.,y,y])/NORM, label=f'q{int(q*100)}: {x:,.2f}')
            p = tf.add_paragraph()
            p.text = f'q{int(q*100)}: {x:,.2f} {cpu_str.upper()}-h'
            p.alignment = PP_ALIGN.LEFT
            p.level = 1
            
        for p in tf.paragraphs[1:]:
            p.runs[0].font.size = font_pt
        if do_save:
            self.save()
        #
    def slide_jobs_topologies(self, SACCT_obj=None, img_path=None, img_name=None,
     verbose=False, do_save=False):
        #,cpus_col='NCPUS', CPU_HOURS_data=None):
        '''
        # Job topologies figures, eg. "distribution of CPU-hours using 1,2,N tasks"
        # TODO: add cpus_col and/or CPU_HOURS_data to better customize this report. This will 
        #.  the same require changes to hpc_lib.py.report_topologies_cpu_compute().
        #.  For now, we can pass SACCT_obj.
        #
        #@ cpus_col: quick hack of a way to switch to cpus_col='NGPUs'. For anything more fancy,
        # substitute SACCT_obj, or submit an entire CPU_HOURS_data vector.
        '''
        SACCT_obj = SACCT_obj or self.SACCT_obj
        
        img_path = img_path or self.img_path
        if img_name is None:
            img_name = 'jobs_topology_cdfs.jpg'
        verbose = verbose or self.verbose
        total_cpu_hours = numpy.sum(SACCT_obj['Elapsed']*SACCT_obj['NCPUS'])*24.
        #
        # TODO: Add discriminators to separate GPU and CPU jobs? We can do this pretty easily
        #. by providing a SACCT_obj[ix].
        fg_topology = SACCT_obj.report_topologies_cpu_compute(SACCT_obj=SACCT_obj)
        img_path_topology = os.path.join(img_path, img_name)
        fg_topology.fig.savefig(img_path_topology)
        #
        # Make the slide:
        prs = self.pptx_report
        #
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        #slide = prs.slides.add_slide(prs.slide_layouts[8])
        #
        #slide.shapes.title.text = f"{partition.upper()} CPU Hours, CDFs by topology"
        slide.shapes.title.text = f"CPU Hours, CDFs by topology"
        #slide.shapes.title.alignment = PP_ALIGN.LEFT
        for pp in slide.shapes.placeholders[0].text_frame.paragraphs:
            #slide.shapes.placeholders[0].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
            pp.alignment = PP_ALIGN.LEFT
        #
        # More sophisticated handling of formatting and spacing.
        # this is a little messy. Inches() converts inches to native size currency (pixels?)
        #  we'll keep human read/writeable units in inches. Only local measurements will be native.
        # Use shortcut width, height, and margins.
        width_0 = self.slide_width
        width   = width_0 - self.margin_left
        # text:
        # note: Inches() returns inches -> native, as a regular float type
        left_text   = pptx.util.Inches(.5+self.margin_left)
        top_text    = pptx.util.Inches(.2 * self.slide_height)
        height_text = pptx.util.Inches(self.slide_height_eff -.1) - top_text #pptx.util.Inches(.8 * self.slide_height)
        width_text  = pptx.util.Inches(.3 * self.slide_width)
        #print(f'** DEBUG: wt, ht: {width_text}, {height_text}')
        #
        # original:
        # left_text   = pptx.util.Inches(.5)
        # top_text    = pptx.util.Inches(2)
        # height_text = pptx.util.Inches(6)
        # width_text  = pptx.util.Inches(3)
        #
        # figure:
        left_pic   = left_text + width_text + pptx.util.Inches(.1)
        top_pic    = top_text
        height_pic = height_text
        width_pic  = pptx.util.Inches(width - .5) - width_text
        # left_pic   = pptx.util.Inches(3.25)
        # top_pic    = pptx.util.Inches(2)
        # height_pic = pptx.util.Inches(4)
        # width_pic  = pptx.util.Inches(6.75)

        pic = slide.shapes.add_picture(os.path.join(img_path_topology), left=left_pic,
                                    top=top_pic, width=width_pic, height=height_pic)
        # 
        # grab the existing bullets-formatted text box:
        bullets_text       = slide.shapes.placeholders[1]
        bullets_text.left  = left_text
        bullets_text.width = width_text
        bullets_text.top   = top_text
        tf = bullets_text.text_frame

        font_pt=pptx.util.Pt(16)
        #p = tf.add_paragraph()
        p = tf.paragraphs[0]
        # {SACCT_obj.partition.upper()}
        p.text = f"{100*fg_topology.quantiles[-1]}% of CPU-hours use less than:"
        p.bullet = False

        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.font.bold = True
        #p.bullet.type = pptx.enum.text.MSO_BULLET_SYMBOL_NONE
        #
        for k, (vl,nm) in enumerate([(fg_topology.quantiles_ncpus[-1], 'CPUs'),
                                    (fg_topology.quantiles_nnodes[-1], 'Nodes'),
                                    (fg_topology.quantiles_ntasks[-1], 'Tasks')]):
            #
            if verbose:
                print('** vl: ', vl)
            #
            p = tf.add_paragraph()
            p.text = f"{vl:.1f}: {nm}"
            p.alignment = PP_ALIGN.LEFT
            p.level = 1

        for nm,vl in [('CPU', fg_topology.cpuh_one_NCPUS), ('Task', fg_topology.cpuh_one_NTASKS),
                    ('Node', fg_topology.cpuh_one_NNODES)]:
            p = tf.add_paragraph()
            pct = 100.*vl/total_cpu_hours
            p.text = f'One {nm}: {pct:.2f}%'
            p.alignment = PP_ALIGN.LEFT
            p.level = 0

        for p in tf.paragraphs[1:]:
            p.runs[0].font.size = font_pt
        if do_save:
            self.save()

class SACCT_PPTX_Deck_Partition(SACCT_PPTX_Deck):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.report_type = "partition"
        self.title_pic_path = 'pptx_templates/IMG_4653.jpeg'

    def main(self, verbose=False):
        '''
        Build report pages.
        '''
        verbose = verbose or self.verbose
        #
        if verbose:
            print(f'*** VERBOSE: Begin building report: {self.report_pathname}')
        #
        self.reset_report()
        #
        # TODO handle null cases (eg, partition with no GPUs skips GPU slides) more completely.
        #. either do not run the slides, or sub "No GPUs", or handle in the slide generation script... or both?
        t_s          = self.slide_title()
        a_a          = self.slide_agenda()
        node_class_summary = self.slide_node_class_summary()
        cpu1         = self.slide_active_cpus()
        cpu_2        = self.slide_active_cpus(gpu_jobs=False)
        pie_cdf_cpus = self.slide_cpus_pie_and_cdf(SACCT_obj=None, SINFO_obj=None,
                group_by='Account', cpus_col='NCPUS', fig_fname=None, group_data=None, sum_data=None)
        topos        = self.slide_jobs_topologies()
        #
        # GPUS (if there are GPU jobs)
        # TODO: Add a "GPUs" intra-deck title slide
        #total_cpu_days = numpy.sum(self.SACCT_obj['NCPUS']*self.SACCT_obj['Elapsed'])
        #total_gpu_days = numpy.sum(self.SACCT_obj['NGPUs']*self.SACCT_obj['Elapsed'])
        if numpy.sum(self.SACCT_obj['NGPUs']*self.SACCT_obj['Elapsed'])>0:
            gpus_activity = self.slide_active_cpus(cpu_jobs=False, gpu_jobs=True, cpu_col='NGPUs')
            pie_cdf_gpus = self.slide_cpus_pie_and_cdf(SACCT_obj=None, SINFO_obj=None,
                    group_by='Account', cpus_col='NGPUs', fig_fname=None, group_data=None, sum_data=None)
            #
            # These are super memory expensive. We need to re-tool.
            # vram_rep = self.slide_gpus_vram_cdfs(SACCT_obj=None, SINFO_obj=None, use_existing_fig=False, nbins=25)
            # gpu_util_rep = self.slide_gpus_util_cdfs(nbins=25)
        
        self.save()

    def slide_title(self, pic_path=None, do_save=False):
        # TITLE SLIDE:
        prs = self.pptx_report
        #partition = self.partition
        SACCT_obj = self.SACCT_obj
        #
        # title_pic is a little bit twitcy, since it assumes a template -- at least for now.
        if pic_path is None:
            pic_path = self.title_pic_path
        #
        slide = prs.slides.add_slide(prs.slide_layouts[0])

        slide.shapes.title.text = f"SACCT Reporting for {self.cluster_name} Partition: {SACCT_obj.partition}"
        slide.placeholders[1].text = f'({str(SACCT_obj.start_date.date())} - {str(SACCT_obj.end_date.date())})'
        # TODO: If user= or group= or account= are included, not those here? Add a special slide to record
        #. detailed runtime parameters?
        #
        #
        if not pic_path.strip() == '':
            pic = slide.placeholders[2].insert_picture(pic_path)
        # pic = slide.shapes.add_picture(figpath, left_pic, top_pic, width=width_pic, height=height_pic)

        if do_save:
            prs.save(self.report_pathname)
        
    def slide_agenda(self, do_save=False):
        prs = self.pptx_report
        # 
        bullet_layout = prs.slide_layouts[1]
        overview_slide  = prs.slides.add_slide(bullet_layout)
        shapes = overview_slide.shapes
        #
        # equivalent:
        # title_shape = shapes.placeholders[0]
        title_shape = shapes.title
        title_shape.text = "Overview and agenda"
        #
        body_shape  = shapes.placeholders[1]
        #
        #
        tf = body_shape.text_frame
        # this is a shortcut to adding the first level 0 bullet.
        #tf.text = 'Find the bullet slide layout.'
        #
        p = tf.add_paragraph()
        p.text = "Partition Node Composition"
        p.level = 0
        # or, for consistency, you canjust do it this way.
        p = tf.add_paragraph()
        p.text = "CPU Activity"
        p.level = 0

        p = tf.add_paragraph()
        p.text = "Active CPUs and jobs"
        p.level=1
        #
        p = tf.add_paragraph()
        p.text = 'Activity breakdown by groups'
        p.level = 1
        #
        p = tf.add_paragraph()
        p.text = 'Job topologies'
        p.level = 1
        #
        p = tf.add_paragraph()
        p.text = 'GPU Activity'
        p.level = 0

        p = tf.add_paragraph()
        p.text = "Active GPUs and jobs"
        p.level=1

        p = tf.add_paragraph()
        p.text = "GPU Activity: By group"
        p.level=1

        p = tf.add_paragraph()
        p.text = "GPU Efficiency: vRAM"
        p.level=1

        p = tf.add_paragraph()
        p.text = "GPU Efficiency: GPU Utilization"
        p.level=1

        if do_save:
            prs.save(report_pathname)
    #
    def slide_node_class_summary(self, SINFO_obj=None, title="Node Class Summary"):
        '''
        # slide with table of Node types and SH-gen info.
        #. This might be problematic for large partitions? we might need to have more options,
        #  multiple slides, etc.
        # NOTE: We only need SINFO. We might introduce an advanced report that shows, eg. if older
        # HW is (not) being used, by combining with SACCT data, but these should be corner cases.
        '''
        #
        HEADER_FILL = RGBColor(0x8C, 0x1D, 0x40)   # Stanford cardinal red
        HEADER_FONT = RGBColor(0xFF, 0xFF, 0xFF)
        TOTAL_FILL = RGBColor(0xE8, 0xE1, 0xD8)    # light neutral
        BODY_FONT = RGBColor(0x22, 0x22, 0x22)
        ROW_ALT_FILL = RGBColor(0xF6, 0xF3, 0xEE)
        ROW_FILL = RGBColor(0xFF, 0xFF, 0xFF)
        #
        #SACCT_obj = SACCT_obj or self.SACCT_obj
        SINFO_obj = SINFO_obj or self.SINFO_obj
        img_path = self.img_path
        #
        if SINFO_obj is None:
            print("*** WARNING: SINFO_obj==None; cannot produce partition_composition slide.")
            return None
        #
        node_classes = SINFO_obj.node_class_summary()
        #
        # the slide:
        prs = self.pptx_report
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        #
        # -- title textbox --
        title_left = pptx.util.Inches(self.margin_left + .65)
        title_top  = pptx.util.Inches(self.margin_top + .1)
        title_width = pptx.util.Inches(self.slide_width_eff - .75) 
        title_height = pptx.util.Inches(.15*self.slide_height_eff)
        #
        # CLAUDE built the whole title_box itself, but it is part of the template, even for the 
        # empty slide.
        #
        # title_box = slide.shapes.add_textbox(left=title_left, top=title_top, width=title_width, height=title_height)
        # tf = title_box.text_frame
        # tf.text = f'title\n{SINFO_obj.partition}'
        # tf.paragraphs[0].font.size = pptx.util.Pt(18)
        # tf.paragraphs[0].font.bold = True
        slide.shapes.title.text = f"Partition Node Summary\n({SINFO_obj.partition})"
        slide.shapes.title.left = title_left
        slide.shapes.title.top  = title_top
        slide.shapes.title.width = title_width
        slide.shapes.title.height = title_height
        #tf.paragraphs[0].font.color.rgb = pptx.dml.color.RGBColor(0x2E, 0x2D, 0x29)
        #
        # -- table --
        rows = node_classes
        cols = node_classes.dtype.names
        #
        n_data_rows = len(rows)
        n_rows = n_data_rows + 2  # header + data + totals
        n_cols = len(cols)
        #
        #table_left = pptx.util.Inches(self.margin_left + .25) #title_left
        table_left = title_left
        #table_top = title_top + title_height + Inches(.5)
        table_top = pptx.util.Inches(self.margin_top + .15*self.slide_height_eff)
        table_width = title_width
        table_height = pptx.util.Inches(self.slide_height - .25 - self.margin_bottom) - table_top
    
        graphic_frame = slide.shapes.add_table(
            n_rows, n_cols, table_left, table_top, table_width, table_height
            )
        table = graphic_frame.table
    
        # column widths: give the node-class name more room
        table.columns[0].width = int(table_width * 0.35)
        remaining = table_width - table.columns[0].width
        for i in range(1, n_cols):
            table.columns[i].width = int(remaining / (n_cols - 1))
        #
        # header row
        for c, name in enumerate(cols):
            _style_cell(table.cell(0, c), name, bold=True,
                        font_color=HEADER_FONT, fill_color=HEADER_FILL, size=15)
        #
        # data rows
        total_nodes = total_cores = total_gpus = 0
        for r, row in enumerate(rows, start=1):
            node_class, n_nodes, n_cores, n_gpus = row
            total_nodes += n_nodes
            total_cores += n_cores
            total_gpus += n_gpus
            fill = ROW_FILL if r % 2 else ROW_ALT_FILL
            _style_cell(table.cell(r, 0), node_class, fill_color=fill,
                        align=PP_ALIGN.LEFT)
            _style_cell(table.cell(r, 1), n_nodes, fill_color=fill)
            _style_cell(table.cell(r, 2), n_cores, fill_color=fill)
            _style_cell(table.cell(r, 3), n_gpus, fill_color=fill)
        #
        # totals row
        total_row_idx = n_rows - 1
        _style_cell(table.cell(total_row_idx, 0), "Total", bold=True,
                    fill_color=TOTAL_FILL, align=PP_ALIGN.LEFT)
        _style_cell(table.cell(total_row_idx, 1), total_nodes, bold=True,
                    fill_color=TOTAL_FILL)
        _style_cell(table.cell(total_row_idx, 2), total_cores, bold=True,
                    fill_color=TOTAL_FILL)
        _style_cell(table.cell(total_row_idx, 3), total_gpus, bold=True,
                    fill_color=TOTAL_FILL)
    
        #return slide
        return node_classes


    #
# Yoder 9 Oct 2026: Move slide_activate_cpus() to base class.
#     def slide_active_cpus(self, SACCT_obj=None, SINFO_obj=None, with_trendline=True,
#           cpu_jobs=True, gpu_jobs=True, plot_max=True, cpu_col='NCPUS', do_save=False):
#         '''
#         # TODO: is this Partition scope, or should it move to the parent/base  class?
#         #
#         # TODO: slide not handling CPUs vs GPUs correctly. When CPU_col is GPUs (or equivalent),
#         #. use GPUs as CPU currency, etc.
#         #
#         # computes and plots timeseries of active CPUs. Includes all CPUs, as opposed to CPU-only jobs
#         # or CPUs supporting GPU jobs.
#         # @with_trendline: include a simple LSQ based trendline over the reporting period.
#         '''
#         #
#         # First, do the computing. We'll do all the slide() things at the end.
#         #
#         SACCT_obj = SACCT_obj or self.SACCT_obj
#         SINFO_obj = SINFO_obj or self.SINFO_obj
#         img_path = self.img_path
#         #
#         # this is going to be a little bit spaghetti-like, but let's just split two types of reports,
#         #. CPU and GPU. Note that CPU then has three sub-types: All jobs (CPU + GPU), CPU-only, GPU-only.
#         #  we'll probably never run CPU analysis on GPU only jobs... but we might, in order to optimize
#         #  GPU server designs.
#         #
#         # Since the principal purpose of this function is to make a PPTX slide, a little bit of sloppy
#         #. business-rules code will just have to suffice, I think.
#         #
#         # For now, just set a type. If we end up with a larger variety of slice types, we'll so something
#         #. more sophisticated here. Note that this will only handle the cosmetic matters. The actual
#         #. selection of the GPUs col, for analysis, is achieved by setting cpu_col='GPUs'. We might
#         #. hack that here...
#         cpu_type = 'cpu'
#         cpu_str = 'CPU'
#         if cpu_col.lower().startswith('ngpu'):
#             # allow flexibility here, and for this col to be more of a "cpu type" switch, rather than col-name.
#             cpu_type = 'gpu'
#             # cpu_col='GPUs'.  # do we want to force this? we're calling it a _col, so allow it to be defined here.
#             # but let's force cpu_job= and gpu_jobs=
#             cpu_jobs = False
#             gpu_jobs = True
#             cpu_str = 'GPU'
#         #
#         if not SINFO_obj is None and plot_max:
#             n_cpu_cpus_max = 0
#             n_gpu_cpus_max = 0
#             if cpu_type == 'cpu':
#                 if cpu_jobs:
#                     n_cpu_cpus_max = SINFO_obj.total_cpu_cpus
#                 if gpu_jobs:
#                     n_gpu_cpus_max = SINFO_obj.total_gpu_cpus
#                 n_cpus_total = n_cpu_cpus_max + n_gpu_cpus_max
#                 #
#             if cpu_type == 'gpu':
#                 n_cpus_total = SINFO_obj.total_gpus

#         # returns a dataclass object
#         # filter report for gpu/cpu with @jobs_summary paramenter:
#         js = SACCT_obj.jobs_summary
#         # my brain is fried; let's just game out this index, then apply logic.
#         #ix_cpu_gpu = numpy.logical_or(numpy.logical_and(ds['NGPUs']>0, gpu_jobs), numpy.logical_and(ds['NGPUs']==0, cpu_jobs))
#         ix_gpu = numpy.logical_and(js['NGPUs']>0,  numpy.array([gpu_jobs for _ in js]) )    # these are GPU jobs AND we include GPU jobs
#         ix_cpu = numpy.logical_and(js['NGPUs']==0, numpy.array([cpu_jobs for _ in js]))    # these are CPU jobs AND we include CPU jobs
#         js = js[numpy.logical_or(ix_gpu, ix_cpu)]
#         #
#  #       rep_cpu_lc = SACCT_obj.report_activecpus_jobs_layercake_and_CDFs(group_by='Partition',
#  #        trendline=with_trendline, cpu_max=(n_cpus_max + n_gpus_max))
#         rep_cpu_lc = SACCT_obj.report_activecpus_jobs_layercake_and_CDFs(group_by='Partition',
#              trendline=with_trendline, cpu_max=n_cpus_total, jobs_summary=js,
#              cpu_col=cpu_col, cpu_lbl_str=f'{cpu_str.upper()}s')

#         #
#         # plot total CPUs in partition. Also, subtract CPUs associated with GPUs. For now, this is just
#         #. something we know. we will need to work harder to get it from data.
#         fg = rep_cpu_lc.fig
#         if cpu_jobs and gpu_jobs:
#             jobs_str = "CPU and GPU jobs"
#         if cpu_jobs and not gpu_jobs:
#             jobs_str = "CPU-only jobs"
#         if gpu_jobs and not cpu_jobs:
#             jobs_str = "GPU jobs"
#         fg.suptitle(f'Active Jobs and {cpu_str.upper()}s: {jobs_str}', size=16)

#         ax = fg.axes[0]
#         ln = ax.lines[0]
#         x_max_cpus = numpy.array([ax.lines[0].get_xdata()[0], ax.lines[0].get_xdata()[-1]])
#         #
#         # max CPUs: Only meaningful if there is some sort of dedicated partition.
#         if not SINFO_obj is None and plot_max:
#             #n_cpus_max = 0
#             #n_gpus_max = 0    # gpu-cpus, not number of GPUs...
#             ax.plot( x_max_cpus, numpy.ones(2)*n_cpus_total, ls='--', lw=3., color='m',
#                   label=f'{cpu_str.upper()}s')
#             # if cpu_jobs:
#             #     #n_cpus_max = SINFO_obj.total_cpu_cpus
#             #     ax.plot( x_max_cpus, numpy.ones(2)*n_cpus_total, ls='--', lw=3.,
#             #     color='m', label='CPUs')
#             # if gpu_jobs:
#             #     #n_gpus_max = SINFO_obj.total_gpu_cpus
#             #     x_max_cpus = numpy.array([ax.lines[0].get_xdata()[0], ax.lines[0].get_xdata()[-1]])
#             #     ax.plot( x_max_cpus, numpy.ones(2)*(n_cpus_total), ls='--', lw=3.,
#             #         color='r', label='+GPUs') 
#         #
#         ax.legend(loc='upper left')
#         img_filepath = os.path.join(img_path, f'active_{cpu_str}_quant.jpg')
#         fg.savefig(img_filepath)
#         #
#         # Now do the slide...
#         prs = self.pptx_report
#         slide = prs.slides.add_slide(prs.slide_layouts[1])
#         #slide = prs.slides.add_slide(prs.slide_layouts[8])
#         #
#         title_slide = slide.shapes.title
#         #slide.shapes.title.text = f"{partition.upper()} Active CPUs and Jobs\n(jobs_str)"
#         title_slide.text = f"Active {cpu_str}s and Jobs, {jobs_str}, {self.cluster_name}.{SACCT_obj.partition} Partition"
#         #
#         # figure:
#         margin_top  = self.margin_top + .25
#         margin_left = self.margin_left + .35
#         #
#         left_text = pptx.util.Inches(margin_left)
#         top_text  = pptx.util.Inches(margin_top + .15*self.slide_height_eff)
#         width_text = pptx.util.Inches(.4* self.slide_width_eff)
#         height_text = pptx.util.Inches(self.slide_height_eff - .5)
#         #
#         left_pic  = left_text + width_text + pptx.util.Inches(.1)
#         width_pic = pptx.util.Inches(self.slide_width - .25) - left_pic
#         top_pic = top_text
#         height_pic = pptx.util.Inches(self.slide_height - .5) - top_pic
#         #
#         #left = pptx.util.Inches(4)
#         #top = pptx.util.Inches(2)
#         #height = pptx.util.Inches(4.75)
#         pic = slide.shapes.add_picture(img_filepath, left_pic, top_pic, height=height_pic, width=width_pic)
#         #
#         bullets_text   = slide.shapes.placeholders[1]
#         bullets_text.left    = left_text
#         bullets_text.width   = width_text
#         bullets_text.top     = top_text
#         bullets_text.height  = height_text
#         #
#         tf = bullets_text.text_frame
#         font_pt=pptx.util.Pt(18)
#         #
#         p = tf.add_paragraph()
#         p.text = f"Top: Time number of active/reserved {cpu_str}s and jobs (time series)"
#         p.alignment = PP_ALIGN.LEFT
#         p.level = 0
#         #
#         p = tf.add_paragraph()
#         p.text = f"Bottom: Cumulative distribution of active/reserved {cpu_str}s"
#         p.alignment = PP_ALIGN.LEFT
#         p.level = 0
#         #
#         p = tf.add_paragraph()
#         p.text = f"Quantiles ({(n_cpus_total):,} total {cpu_str}): "
#         p.alignment = PP_ALIGN.LEFT
#         p.level = 0
#         #
#         # NOTE: We'e asking for errors/exceptions when n_cpus_total is not defined, but maybe
#         #. fix it later. Right now, this is in a partition-specific class.
#         for k, (q,Q) in enumerate(rep_cpu_lc.Qs_cpus[::-1]):
#             p = tf.add_paragraph()
#             p.text = f"{int(100*q)}th: {Q:,.1f} {cpu_str} ({100*(Q/n_cpus_total):.2f}%)"
#             p.alignment = PP_ALIGN.LEFT
#             p.level = 1
#         #p = tf.add_paragraph()
#         #p.text = f"90th pctl, CPUS: {rep_cpu_CPU_jobs.qs_cpus[-1]:,.2f}/{n_cpus_only_serc:,} ({100*(rep_cpu_CPU_jobs.qs_cpus[-1]/n_cpus_only_serc):.2f}%)"
#         #p.alignment = PP_ALIGN.LEFT
#         #p.level = 0

#         if with_trendline:
#             p = tf.add_paragraph()
#             p.text = f"6 month trend: {'+' if rep_cpu_lc.trend_cpus >=0 else '-'} {rep_cpu_lc.trend_cpus:.2f} cpus/day"
#             p.alignment = PP_ALIGN.LEFT
#             p.level = 0

#         for p in tf.paragraphs[1:]:
#             p.runs[0].font.size = font_pt

#         if do_save:
#             prs.save(report_pathname)

#         return rep_cpu_lc
#
#
class SACCT_PPTX_Deck_Group(SACCT_PPTX_Deck):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.report_type = "group"
        self.title_pic_path = 'pptx_templates/IMG_4653.jpeg'

    def main(self, verbose=False):
        '''
        Build report pages.
        '''
        verbose = verbose or self.verbose
        #
        if verbose:
            print(f'*** VERBOSE: Begin building report: {self.report_pathname}')
        #
        self.reset_report()
        #
        # TODO handle null cases (eg, partition with no GPUs skips GPU slides) more completely.
        #. either do not run the slides, or sub "No GPUs", or handle in the slide generation script... or both?
        t_s          = self.slide_title()
        a_a          = self.slide_agenda()
        sl_members   = self.slide_group_membership()
        cpu1         = self.slide_active_cpus()
        if numpy.sum(self.SACCT_obj['NGPUs']*self.SACCT_obj['Elapsed'])>0:
            cpu_2        = self.slide_active_cpus(gpu_jobs=False)
        pie_cdf_cpus = self.slide_cpus_pie_and_cdf(SACCT_obj=None, SINFO_obj=None,
                group_by='Partition', cpus_col='NCPUS', fig_fname=None, group_data=None, sum_data=None)
        # Add partition use summary (Pie, CDF?)
        topos        = self.slide_jobs_topologies()
        #
        # GPUS (if there are GPU jobs)
        # TODO: Add a "GPUs" intra-deck title slide
        #total_cpu_days = numpy.sum(self.SACCT_obj['NCPUS']*self.SACCT_obj['Elapsed'])
        #total_gpu_days = numpy.sum(self.SACCT_obj['NGPUs']*self.SACCT_obj['Elapsed'])
        if numpy.sum(self.SACCT_obj['NGPUs']*self.SACCT_obj['Elapsed'])>0:
            gpus_activity = self.slide_active_cpus(cpu_jobs=False, gpu_jobs=True, cpu_col='NGPUs')

            pie_cdf_gpus = self.slide_cpus_pie_and_cdf(SACCT_obj=None, SINFO_obj=None,
                    group_by='Partition', cpus_col='NGPUs', fig_fname=None, group_data=None, sum_data=None)
            #
            # These are super memory expensive. We need to re-tool.
            # vram_rep = self.slide_gpus_vram_cdfs(SACCT_obj=None, SINFO_obj=None, use_existing_fig=False, nbins=25)
            # gpu_util_rep = self.slide_gpus_util_cdfs(nbins=25)
        
        self.save()

    def slide_title(self, pic_path=None, do_save=False):
        # TITLE SLIDE:
        prs = self.pptx_report
        #partition = self.partition
        SACCT_obj = self.SACCT_obj
        #
        # title_pic is a little bit twitcy, since it assumes a template -- at least for now.
        if pic_path is None:
            pic_path = self.title_pic_path
        #
        slide = prs.slides.add_slide(prs.slide_layouts[0])

        slide.shapes.title.text = f"SACCT Reporting for {self.cluster_name} Group: {SACCT_obj.group}"
        slide.placeholders[1].text = f'({str(SACCT_obj.start_date.date())} - {str(SACCT_obj.end_date.date())})'
        # TODO: If user= or group= or account= are included, not those here? Add a special slide to record
        #. detailed runtime parameters?
        #
        #
        if not pic_path.strip() == '':
            pic = slide.placeholders[2].insert_picture(pic_path)
        # pic = slide.shapes.add_picture(figpath, left_pic, top_pic, width=width_pic, height=height_pic)

        if do_save:
            prs.save(self.report_pathname)
        
    def slide_agenda(self, do_save=False):
        prs = self.pptx_report
        # 
        bullet_layout = prs.slide_layouts[1]
        overview_slide  = prs.slides.add_slide(bullet_layout)
        shapes = overview_slide.shapes
        #
        # equivalent:
        # title_shape = shapes.placeholders[0]
        title_shape = shapes.title
        title_shape.text = "Overview and agenda"
        #
        body_shape  = shapes.placeholders[1]
        #
        #
        tf = body_shape.text_frame
        # this is a shortcut to adding the first level 0 bullet.
        #tf.text = 'Find the bullet slide layout.'
        #
        # Replace with members?
        p = tf.add_paragraph()
        p.text = "Group membership"
        p.level = 0
        # or, for consistency, you canjust do it this way.
        p = tf.add_paragraph()
        p.text = "CPU Activity"
        p.level = 0

        p = tf.add_paragraph()
        p.text = "Active CPUs and jobs"
        p.level=1
        #
        p = tf.add_paragraph()
        p.text = 'Activity breakdown by Partition'
        p.level = 1
        #
        p = tf.add_paragraph()
        p.text = 'Job topologies'
        p.level = 1
        #
        p = tf.add_paragraph()
        p.text = 'GPU Activity'
        p.level = 0

        p = tf.add_paragraph()
        p.text = "Active GPUs and jobs"
        p.level=1

        p = tf.add_paragraph()
        p.text = "GPU Activity: By Partition"
        p.level=1

        # p = tf.add_paragraph()
        # p.text = "GPU Efficiency: vRAM"
        # p.level=1

        # p = tf.add_paragraph()
        # p.text = "GPU Efficiency: GPU Utilization"
        # p.level=1

        if do_save:
            prs.save(report_pathname)
    #
    def slide_group_membership(self):
        #, active_only=True):
        # TODO: Get group membership from `id` and unique(uerid)?
        #. For active_only, take names only from SACCT. for ==Fasle, take from an `id` call. (and maybe don't
        #. bother to develop this...)
        # bullet out like:
        # Name (PI), cpu_hours, gpu_hours
        # NAME (group if not PI?): cpu_hours, gpu_hous
        #
        #
        HEADER_FILL = RGBColor(0x8C, 0x1D, 0x40)   # Stanford cardinal red
        HEADER_FONT = RGBColor(0xFF, 0xFF, 0xFF)
        TOTAL_FILL = RGBColor(0xE8, 0xE1, 0xD8)    # light neutral
        BODY_FONT = RGBColor(0x22, 0x22, 0x22)
        ROW_ALT_FILL = RGBColor(0xF6, 0xF3, 0xEE)
        ROW_FILL = RGBColor(0xFF, 0xFF, 0xFF)
        #
        #SACCT_obj = SACCT_obj or self.SACCT_obj
        img_path = self.img_path
        #
        group_members = numpy.unique(self.SACCT_obj[['User', 'Group']])
        # 
        #
        # the slide:
        prs = self.pptx_report
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        #
        # -- title textbox --
        title_left = pptx.util.Inches(self.margin_left + .65)
        title_top  = pptx.util.Inches(self.margin_top + .1)
        title_width = pptx.util.Inches(self.slide_width_eff - .75) 
        title_height = pptx.util.Inches(.15*self.slide_height_eff)
        #
        # CLAUDE built the whole title_box itself, but it is part of the template, even for the 
        # empty slide.
        #
        # title_box = slide.shapes.add_textbox(left=title_left, top=title_top, width=title_width, height=title_height)
        # tf = title_box.text_frame
        # tf.text = f'title\n{SINFO_obj.partition}'
        # tf.paragraphs[0].font.size = pptx.util.Pt(18)
        # tf.paragraphs[0].font.bold = True
        slide.shapes.title.text = f"Active Group Members\n({self.SACCT_obj.group})"
        slide.shapes.title.left = title_left
        slide.shapes.title.top  = title_top
        slide.shapes.title.width = title_width
        slide.shapes.title.height = title_height
        #tf.paragraphs[0].font.color.rgb = pptx.dml.color.RGBColor(0x2E, 0x2D, 0x29)
        #
        
        # # -- table --
        # rows = node_classes
        # cols = node_classes.dtype.names
        # #
        # n_data_rows = len(rows)
        # n_rows = n_data_rows + 2  # header + data + totals
        # n_cols = len(cols)
        # #
        # #table_left = pptx.util.Inches(self.margin_left + .25) #title_left
        # table_left = title_left
        # #table_top = title_top + title_height + Inches(.5)
        # table_top = pptx.util.Inches(self.margin_top + .15*self.slide_height_eff)
        # table_width = title_width
        # table_height = pptx.util.Inches(self.slide_height - .25 - self.margin_bottom) - table_top
    
        # graphic_frame = slide.shapes.add_table(
        #     n_rows, n_cols, table_left, table_top, table_width, table_height
        #     )
        # table = graphic_frame.table
    
        # # column widths: give the node-class name more room
        # table.columns[0].width = int(table_width * 0.35)
        # remaining = table_width - table.columns[0].width
        # for i in range(1, n_cols):
        #     table.columns[i].width = int(remaining / (n_cols - 1))
        # #
        # # header row
        # for c, name in enumerate(cols):
        #     _style_cell(table.cell(0, c), name, bold=True,
        #                 font_color=HEADER_FONT, fill_color=HEADER_FILL, size=15)
        # #
        # # data rows
        # total_nodes = total_cores = total_gpus = 0
        # for r, row in enumerate(rows, start=1):
        #     node_class, n_nodes, n_cores, n_gpus = row
        #     total_nodes += n_nodes
        #     total_cores += n_cores
        #     total_gpus += n_gpus
        #     fill = ROW_FILL if r % 2 else ROW_ALT_FILL
        #     _style_cell(table.cell(r, 0), node_class, fill_color=fill,
        #                 align=PP_ALIGN.LEFT)
        #     _style_cell(table.cell(r, 1), n_nodes, fill_color=fill)
        #     _style_cell(table.cell(r, 2), n_cores, fill_color=fill)
        #     _style_cell(table.cell(r, 3), n_gpus, fill_color=fill)
        # #
        # # totals row
        # total_row_idx = n_rows - 1
        # _style_cell(table.cell(total_row_idx, 0), "Total", bold=True,
        #             fill_color=TOTAL_FILL, align=PP_ALIGN.LEFT)
        # _style_cell(table.cell(total_row_idx, 1), total_nodes, bold=True,
        #             fill_color=TOTAL_FILL)
        # _style_cell(table.cell(total_row_idx, 2), total_cores, bold=True,
        #             fill_color=TOTAL_FILL)
        # _style_cell(table.cell(total_row_idx, 3), total_gpus, bold=True,
        #             fill_color=TOTAL_FILL)
    
        # #return slide
        # return group_members

        return None
#
#
# these constants go with the _style_cell() functionn below, , part of slide_node_class_summary()  above.
# TODO: this sort of thing is consequent of using AI to write code, without full context. It should be
#. cleaned up. Maybe nest these constants into the 
# HEADER_FILL = RGBColor(0x8C, 0x1D, 0x40)   # Stanford cardinal red
# HEADER_FONT = RGBColor(0xFF, 0xFF, 0xFF)
# TOTAL_FILL = RGBColor(0xE8, 0xE1, 0xD8)    # light neutral
# BODY_FONT = RGBColor(0x22, 0x22, 0x22)
# ROW_ALT_FILL = RGBColor(0xF6, 0xF3, 0xEE)
# ROW_FILL = RGBColor(0xFF, 0xFF, 0xFF)
def _style_cell(cell, text, *, bold=False, font_color=RGBColor(0x22, 0x22, 0x22),
                 fill_color=None, align=PP_ALIGN.CENTER, size=14):
    cell.text = str(text)
    if fill_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_color
    cell.vertical_anchor = 1  # middle
    para = cell.text_frame.paragraphs[0]
    para.alignment = align
    run = para.runs[0]
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = font_color

def plot_CDF_quantiles(hh, quantiles=[.5, .75, .9], ax=None, ls='-', lw=3):
    '''
    # plot quantile steps for a provided CDF (up from x to the curve; left to 0)
    # @hh: Output from plt.hist(cumulative=true)
    # @quantiles: quantiles to find and plot
    # @ax: An axis for plotting
    # @ls, @lw; line formatting passed to plotting routine
    '''
    #
    q_steps = []
    for q in quantiles:
        k = hh[0].searchsorted(q)
        y = numpy.mean(hh[0][max(k-1,0):k])
        x = numpy.mean(hh[1][k:min(k+1, len(hh[1]))])   # x-axis is len=N+1
        #
        q_steps += [[q,x,y]]
        #
        #ax.plot([x, x, hh[1][1]], [hh[0][0], y, y])
        #ax.plot([x, x, 0.], [0., y, y], ls=ls, lw=lw, label=f'q{int(100*q)} = {x:.2f}')
        ax.plot([x, x, 0.], [0., q, q], ls=ls, lw=lw, label=f'q{int(100*q)} = {x:.2f}')
    #
    return q_steps

def plot_CDF_xsteps(hh, steps=[24, 32, 40, 80], ax=None, ls='--', lw=3):
    '''
    # plot x-steps and percentiles for a provided CDF (up from x to the curve; left to 0).
    #. Like quantiles, except the x-values are specified.
    # @hh: Output from plt.hist(cumulative=true)
    # @steps: steps to find percentiles
    # @ax: An axis for plotting
    # @ls, @lw; line formatting passed to plotting routine
    '''
    #
    x_steps = []
    for s in steps:
        # NOTE: len(hh[1]) == len(hh[0]+1 , or maybe +2 ? Point is, the x-axis starts with a 0.
        k = min(hh[1].searchsorted(s) + 1, len(hh[1]-1) )
        #
        y = numpy.mean(hh[0][max(k-2,0) : min(k-1, len(hh[1]))])
        #
        #x = numpy.mean(hh[1][max(k-1,0):min(k,len(hh[1]))])
        x = s
        #
        x_steps += [[s,x,y]]
        ax.plot([x,x,0], [0,y,y], ls=ls, lw=lw, label=f'{s}: {100*y:.2f}%')
    return x_steps

#####################
#####################
#
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Use this module to run PPTX SACCT reports on Sherlock, or other HPC."
    )

    parser.add_argument('--test', action='store_true', required=False, help='Use this option to test the arg parser and front matter of the module')
    parser.add_argument('--report_type', type=str, required=False, default='partition',
     help='Type of report to run, eg. base, partition, user, group'
     )
     
    parser.add_argument('--report_len_days', type=int, required=False, default=180,
        help='Length of report, in number of days. start_dtm can be calculated from this number'
    )
    
    parser.add_argument(
        '--end_dtm',
        #type=dtm.date,
        type = str,
        required=False,
        default=dtm.datetime.now(),
        help='End date of the reporting period, as a datetime.datetime, in format YYYY-MM-DD'
    )
    
    parser.add_argument(
        '--start_dtm',
        type=str,
        required=False,
        default=None,
        help='Start date of reporting period. Alternatively, report_len_days and end_dtm can be provided and this value is calculated.'
    )
    #
    parser.add_argument("--partition", type=str, required=False, default=None, help="Slurm partition name.")
    parser.add_argument("--group", type=str, required=False, default=None, help="Account/group name.")
    parser.add_argument("--user", dest="user", required=False, type=str, default=None, help="Username to filter on.")
    parser.add_argument("--ncpu", dest="n_cpus", type=int, default=None, help="Number of CPUs the SACCT_obj will use")
    parser.add_argument("--delim_sacct", type=str, default="*", help="Field delimiter for sacct output, usually '*'.")
    parser.add_argument("--sacct-data-path", default="sacct_data", type=str, help="Path to sacct data file.")
    parser.add_argument("--pptx_path", default="pptx_path", type=str, help="Path to store PPTX presentation.")
    parser.add_argument("--pptx_name", default=None, type=str, help="Name of PPTX report. By default, the name will be calculated in code.")
    ####
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    parser.add_argument("--pptx_subquery_days", type=int, default=7, help="Length of SACCT subquerries")
    #
    return parser.parse_args(argv)

def info():
    print('** Module to produce partition-type SLURM accounting, PPTX reports.')



def main(argv=None):
    args = parse_args(argv)
    #
    if args.test:
        print('** --test parameter passed.')
        print(f'** partition, group, user, ncpus: {args.partition}, {args.group}, {args.user}, {args.n_cpus}, {args.report_len_days}')
        #
        # must return 0 or the bash script interprets the return as an error.
        return 0
    #
    #for i in range(args.count):
    #    print(f"Hello, {args.name}! ({i + 1}/{args.count})")
    print(f'** partition, group, user, ncpus: {args.partition}, {args.group}, {args.user}, {args.n_cpus}, {args.report_len_days}')
    report_type = args.report_type
    #
    # Put all the variables into a dictionary, so we can mange them more easily? It saves us some coding
    #  for some validation steps, --verbose DEBUG/diagnostic statements, etc. but it adds almost as much
    #  overhead, so let's put a pin in it.
    #
    n_cpus = args.n_cpus
    if n_cpus == 0:
        n_cpus = None
    if not n_cpus is None:
        n_cpus = int(os.environ.get('SLURM_CPUS_ON_NODE', 1))
    #
    ##########
    # Start and End dates (and runtime length):
    end_dtm         = args.end_dtm
    start_dtm       = args.start_dtm
    report_len_days = args.report_len_days
    pptx_subquery_days  = args.pptx_subquery_days
    # I think these might get automagically converted by argparser.... even though we define them as str?
    if not end_dtm is None and isinstance(end_dtm, str):
        end_dtm = dtm.datetime.strptime(args.end_dtm, "%Y-%m-%d")
    if not start_dtm is None and isinstance(end_dtm, str):
        start_dtm = dtm.datetime.strptime(args.start_dtm, "%Y-%m-%d")
    if not report_len_days is None:
        report_len_days = int(report_len_days)
    #
    # start_dtm = args.start_dtm
    # if isinstance(start_dtm, str):
    #     start_dtm = dtm.datetime.strptime(args.start_dtm, "%Y-%m-%d")
    # #
    # report_len_days = int(args.report_len_days)
    # #
    # # NOTE: We should probably forego this start-end logig here. SACCT_obj should handle this
    # #.  hierarchy, so long as dates are passed as date() and blanks as None
    # # start and end dates: we want a good logic here, so we can provide start + end, start + length, end + length .
    # # start + len
    # if not start_dtm is None and end_dtm is None:
    #     end_dtm = start_dtm + dtm.timedelta(days=report_len_days)
    # # no start, no end:
    # if end_dtm is None and start_dtm is None:
    #     end_dtm = dtm.datetime.now()
    # #
    # # At this point, we have an end_dtm and start_dtm is only None if end_dtm was originally not.
    # if start_dtm is None:
    #     start_dtm = end_dtm - dtm.timedelta(days=report_len_days)
    # #
    # # and for some reason I don't recall, we need date() objects, not datetime():
    # # (but note that in our notebooks, we convert to date(), then subtract tinmedelta, so keep an eye on this...
    # report_len_days = (report_len_days or (end_dtm - start_dtm).days)
    # end_dtm   = end_dtm.date()
    # start_dtm = start_dtm.date()
    ##########
    ##########
    #
    partition   = args.partition
    user        = args.user
    group      = args.group
    delim_sacct = args.delim_sacct
    sacct_data_path = args.sacct_data_path
    pptx_path = (args.pptx_path or 'pptx_path')
    #
    pptx_name = args.pptx_name
    if isinstance(pptx_name, str):
        pptx_name = pptx_name.strip()
    if pptx_name == '':
        pptx_name = None 
    #
    for vr in [partition,user,group,delim_sacct,sacct_data_path,n_cpus]:
        if str(vr).upper() == 'NONE':
            vr = None
            #
    #   #
    #
    verbose = args.verbose
    if verbose:
        print(f"Running with user={user}, partition={partition}, group={group}, start_date={start_dtm}, end_dtm={end_dtm},\
              report_len_days={report_len_days}, delim={delim_sacct}, data_path={sacct_data_path}")
    #
    # TODO: Ok, so put all the PPTX sub classes here, in one .py module? One per report type?
    #. Then, one launcher, with a 'report-flavor' option? 
    #. 1) There is quite a bit to the arg parsing
    #. 2) Looks like there might be more functions abstracted to multiple reports than originally
    #.   anticipated
    #. So let's put it all in one place -- or at least put some in the same place. We'll use
    #. plain-ole if-logic to call the correct report class.
    #
    kwargs_pptx = {
        'partition': partition,
        'group': group,
        'user': user,
        'start_dtm': start_dtm,
        'end_dtm': end_dtm,
        'report_len_days': report_len_days,
        'n_cpus': n_cpus,
        'delim_sacct': delim_sacct,
        'sacct_data_path': sacct_data_path,
        'report_path': pptx_path,
        'report_name': pptx_name,
        'verbose': verbose,
        'subquery_days': pptx_subquery_days
        }
    for ky,vl in kwargs_pptx.items():
        #print(f'** **: {ky}, {vl}')
        if str(vl).lower() == "none":
            kwargs_pptx[ky] =  None
        #
    #
#     report = SACCT_PPTX_Deck(partition=partition, group=group, user=user,
#                              start_dtm=start_dtm, end_dtm=end_dtm, report_len_days=report_len_days, n_cpus=n_cpus,
#                           delim_sacct=delim_sacct, sacct_data_path=sacct_data_path,
#                           report_path=pptx_path, report_name=pptx_name
#                             )
# #     , slides_list=None,
# #                           extra_slide_types=None
    if verbose:
        print(f"** DEBUG: Still testing; kwargs:")
        for ky,vl in kwargs_pptx.items():
            print(f'{ky}: {vl}')
    report_type=report_type.lower()
    if report_type == 'base':
        report = SACCT_PPTX_Deck(**kwargs_pptx)
        rep_stat = report.main()
    elif report_type == 'partition':
        print(f'*** Run SACCT_PPTX_Deck_Partition with **kwargs: \n {kwargs_pptx}')
        report = SACCT_PPTX_Deck_Partition(**kwargs_pptx)
        print(f'*** Report instantiated at {report.report_path}. Now, build pages.')
        rep_stat = report.main()
    elif report_type == 'group':
        print(f'*** Run SACCT_PPTX_Deck_Group with **kwargs: \n {kwargs_pptx}')
        report = SACCT_PPTX_Deck_Group(**kwargs_pptx)
        print(f'*** Report instantiated at {report.report_path}. Now, build pages.')
        rep_stat = report.main()
    
    return 0
 
 
if __name__ == "__main__":
    sys.exit(main())
 
