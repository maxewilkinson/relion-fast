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
/*
 * relion_run_motioncorr_fast_mpi: same arguments and outputs as relion_run_motioncorr_mpi --use_own,
 * with the motion correction done on the GPU (see README_fast.md).
 */
#include <src/motioncorr_runner_mpi.h>

int main(int argc, char *argv[])
{
	MotioncorrRunnerMpi prm;
	prm.fast_mode = true;

	try
	{
		prm.read(argc, argv);
		prm.fast_mode = true;
		prm.initialise();
		prm.run();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
	}
	MPI_Barrier(MPI_COMM_WORLD);
	return RELION_EXIT_SUCCESS;
}
