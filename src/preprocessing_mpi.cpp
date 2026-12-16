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
#include "src/preprocessing_mpi.h"

void PreprocessingMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	// First read in non-parallelisation-dependent variables
	Preprocessing::read(argc, argv, node->rank);

	int mpi_section = parser.addSection("MPI options");
	// (default was 8: particles were appended to their stacks one by one, with a file lock each, which stalled network
	// file systems with many processes; stacks are now written in one go, see Preprocessing::copyStagedStack)
	max_mpi_nodes =textToInteger(parser.getOption("--max_mpi_nodes", "Limit the number of effective MPI nodes to protect from too heavy disk I/O (thus ignoring larger values from mpirun)", "64"));

	// Don't put any output to screen for mpi followers
	verb = (node->isLeader()) ? 1 : 0;

	// Possibly also read parallelisation-dependent variables here

	// Print out MPI info
	printMpiNodesMachineNames(*node);
}

void PreprocessingMpi::runExtractParticles()
{
	// Total number of nodes is limited to max_mpi_nodes
	long int my_nr_mics;
	if (node->rank < max_mpi_nodes)
	{

		// Each node until max_mpi_nodes does part of the work (SLURM array: of this task's part of the micrographs)
		long int nr_mics = MDmics.numberOfObjects();
		long int my_first_mic, my_last_mic;
		int my_nr_nodes = XMIPP_MIN(max_mpi_nodes, node->size);
		std::vector<bool> my_mics; // SLURM array: this process's micrographs, my_first_mic and my_last_mic count within slurm_array_mics
		if (slurm_array.active)
		{
			divide_equally(slurm_array_mics.size(), my_nr_nodes, node->rank, my_first_mic, my_last_mic);
			my_mics.resize(nr_mics, false);
			for (long int i = my_first_mic; i <= my_last_mic; i++) my_mics[slurm_array_mics[i]] = true;
		}
		else
			divide_equally(nr_mics, my_nr_nodes, node->rank, my_first_mic, my_last_mic);
		my_nr_mics = my_last_mic - my_first_mic + 1;
		long int my_count = 0; // (for the progress bar)
		//std::cerr << " rank= " << node->rank << " my_first_mic= "<<my_first_mic<< " mylastmic= "<< my_last_mic<< " max_mpi_nodes= "<<max_mpi_nodes<<std::endl;

		int barstep = XMIPP_MAX(1, my_nr_mics / 60);
		if (verb > 0)
		{
			std::cout << " Extracting particles from the micrographs ..." << std::endl;
		}
		// (SLURM array: progress of all tasks and processes)
		slurm_array.initProgressBar(my_nr_mics, verb, node->rank);

		FileName fn_mic, fn_olddir = "";
		long int imic = 0;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDmics)
		{
			if (slurm_array.active ? (bool)my_mics[imic] : (imic >= my_first_mic && imic <= my_last_mic))
			{

				// Abort through the pipeline_control system
				if (pipeline_control_check_abort_job())
					MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);

				MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
				int optics_group = obsModelMic.getOpticsGroup(MDmics);

				// Set the pixel size for this micrograph
				angpix = obsModelMic.getPixelSize(optics_group);
				// Also set the output_angpix (which could be rescaled)
				output_angpix = angpix;
				if (do_rescale)
					output_angpix *= (RFLOAT)extract_size / (RFLOAT)scale;

				// Check new-style outputdirectory exists and make it if not!
				FileName fn_dir = getOutputFileNameRoot(fn_mic);
				fn_dir = fn_dir.beforeLastOf("/");
				if (fn_dir != fn_olddir && !exists(fn_dir))
				{
					// Make a Particles directory
					mktree(fn_dir);
					fn_olddir = fn_dir;
				}

				if (my_count % barstep == 0 || slurm_array.active)
					slurm_array.progressBar(my_count);
				my_count++;

				extractParticlesFromFieldOfView(fn_mic, imic);
			}
			imic++;
		}
		if (slurm_array.active)
			slurm_array.progressBar(my_nr_mics);
	}

	// Wait until all nodes have finished to make final star file
	MPI_Barrier(MPI_COMM_WORLD);

	if (node->isLeader())
	{
		if (!slurm_array.active)
			slurm_array.progressBar(my_nr_mics);
		// SLURM array: only the last task to finish joins the STAR files
		if (!slurm_array.active || slurm_array.taskFinished(slurm_array_mics.size(), "micrographs",
				fn_part_star + (fn_pick_star != "" ? " and " + fn_pick_star : "")))
		{
			if (slurm_array.active) verb = 1;
			Preprocessing::joinAllStarFiles();
			slurm_array.cleanup();
		}
	}
	else
		slurm_array.followerDone();
}

void PreprocessingMpi::run()
{
	// Extract and operate on particles in parallel
	if (do_extract)
	{
		runExtractParticles();
	}
	// The following has not been parallelised....
	else if (fn_operate_in != "" && node->isLeader())
		Preprocessing::runOperateOnInputFile();

	if (verb > 0)
		std::cout << " Done preprocessing!" <<std::endl;
}
