/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include <src/autopicker.h>
#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_autopicker.h>
#elif _HIP_ENABLED
#include <src/acc/hip/hip_autopicker.h>
#endif

int main(int argc, char *argv[])
{
	AutoPicker prm;

	try
	{
		prm.read(argc, argv);

		prm.initialise();

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
		std::stringstream didSs;
		if (prm.do_gpu && prm.todo_anything)
		{
			didSs << "AP";
			prm.deviceInitialise();
		}

		if (!prm.todo_anything && !prm.do_topaz_train)
			; // nothing (left) to pick
		else if (prm.do_gpu && !(prm.do_topaz_train || prm.do_topaz_extract))
		{
			prm.gpuPicker = (void*) new AutoPickerAccGPU((AutoPicker*)&prm, didSs.str().c_str());
			((AutoPickerAccGPU*)prm.gpuPicker)->run();
		}
		else
#endif
		{
			if (prm.do_topaz_train) prm.trainTopaz();
			else prm.run();
		}

		// SLURM array: only the last task to finish writes autopick.star and logfile.pdf
		if (!prm.do_topaz_train && (!prm.slurm_array.active ||
				prm.slurm_array.taskFinished(prm.fn_micrographs.size(), "micrographs", prm.fn_odir + prm.fn_out + ".star and logfile.pdf")))
		{
			if (prm.slurm_array.active) prm.verb = 1;
			prm.generatePDFLogfile();
			prm.slurm_array.cleanup();
		}

#ifdef TIMING
		std::cout << "timings:" << std::endl;
		prm.timer.printTimes(false);
#endif
	}
	catch (RelionError XE)
	{
		//prm.usage();
		std::cerr << XE;

		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}

