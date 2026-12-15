/***************************************************************************
 *
 * relion_refine_fast_mpi: identical command-line interface to relion_refine_mpi,
 * but runs the optimised ("fast") code paths. See src/fast/ for details.
 *
 ***************************************************************************/

#include <src/ml_optimiser_mpi.h>

int main(int argc, char **argv)
{
	MlOptimiserMpi optimiser;
	optimiser.fast_mode = true;

	try
	{
		// Read in parameters from the command line
		optimiser.read(argc, argv);
		optimiser.fast_mode = true;

		// Set things up
		optimiser.initialise();

		// Iterate
		optimiser.iterate();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);

		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
