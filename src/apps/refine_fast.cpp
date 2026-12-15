/***************************************************************************
 *
 * relion_refine_fast: identical command-line interface to relion_refine,
 * but runs the optimised ("fast") code paths. See src/fast/ for details.
 *
 ***************************************************************************/

#include <src/ml_optimiser.h>

int main(int argc, char **argv)
{
	MlOptimiser optimiser;
	optimiser.fast_mode = true;

	try
	{
		// Read in parameters from the command line
		optimiser.read(argc, argv);
		optimiser.fast_mode = true;

		// Set up things
		optimiser.initialise();

		// Do the real work
		optimiser.iterate();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;

		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
