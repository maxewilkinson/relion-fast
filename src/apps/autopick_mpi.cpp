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
#include <src/autopicker_mpi.h>
#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_autopicker.h>
#elif _HIP_ENABLED
#include <src/acc/hip/hip_autopicker.h>
#endif

int main(int argc, char *argv[])
{
	AutoPickerMpi prm;

	try
	{
		prm.read(argc, argv);

		prm.initialise(prm.getRank());

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
		std::stringstream didSs;
		if (prm.do_gpu && prm.todo_anything)
		{
			didSs << "APr" << prm.getRank();
			prm.deviceInitialise();
		}

		if (!prm.todo_anything && !prm.do_topaz_train)
			; // nothing (left) to pick
		else if (prm.do_gpu && !(prm.do_topaz_train || prm.do_topaz_extract))
		{
			prm.gpuPicker = (void*) new AutoPickerAccGPU((AutoPickerMpi*)&prm, didSs.str().c_str());
			((AutoPickerAccGPU*)prm.gpuPicker)->run();
		}
		else
#endif
		{
			if (prm.do_topaz_train)
			{
				// only leader trains!
				if (prm.getRank() == 0) prm.trainTopaz();
				else std::cerr << " WARNNG: rank " << prm.getRank() << " is doing nothing in training as it hasn't been parallelised ..." << std::endl;
			}
			else prm.run();
		}

		MPI_Barrier(MPI_COMM_WORLD);
		// SLURM array: only the last task to finish writes autopick.star and logfile.pdf
		if (prm.getRank() == 0 && !prm.do_topaz_train)
		{
			if (!prm.slurm_array.active ||
					prm.slurm_array.taskFinished(prm.fn_micrographs.size(), "micrographs", prm.fn_odir + prm.fn_out + ".star and logfile.pdf"))
			{
				if (prm.slurm_array.active) prm.verb = 1;
				prm.generatePDFLogfile();
				prm.slurm_array.cleanup();
			}
		}
		else if (prm.getRank() != 0)
			prm.slurm_array.followerDone();
	}

	catch (RelionError XE)
	{
		if (prm.verb > 0)
    			//prm.usage();
		std::cerr << XE;
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);

		return RELION_EXIT_FAILURE;
	}

        MPI_Barrier(MPI_COMM_WORLD);
	return RELION_EXIT_SUCCESS;
}

