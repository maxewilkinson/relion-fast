/***************************************************************************
 *
 * SLURM job arrays for jobs that process micrographs (or movies) independently: every array task processes one
 * contiguous part of the input list, and the last task to finish writes the joined output files and reports the end
 * of the job to the pipeline (RELION_JOB_EXIT_SUCCESS). Used through --slurm_array.
 *
 * Tasks write a marker file <job>/.slurm_array_<SLURM_ARRAY_JOB_ID>/task<k>.done when their part is done. The task
 * that finds all markers claims the output with an exclusively created file (O_CREAT|O_EXCL), so that exactly one
 * task writes it even if several finish at the same time. A task that is stopped (wall time, scancel, error) never
 * writes its marker, so the job is not reported as finished; the SLURM template marks it as failed, and continuing
 * the job (--only_do_unfinished) processes the remaining micrographs.
 *
 ***************************************************************************/

#ifndef SLURM_ARRAY_H_
#define SLURM_ARRAY_H_

#include <string>
#include <vector>
#include <ctime>
#include "src/filename.h"

class SlurmArray
{
public:
	bool requested;   // --slurm_array was given
	bool active;      // ... and this is one task of a SLURM array of at least 2 tasks
	int task, count;  // 0-based task number and number of tasks
	std::string job_id;
	FileName fn_out;  // job directory (with trailing /)
	time_t start;

	SlurmArray(): requested(false), active(false), task(0), count(1), start(time(NULL)) {}

	// Read SLURM_ARRAY_TASK_ID/COUNT/MIN and SLURM_ARRAY_JOB_ID. Outside a SLURM array job, everything is processed
	// as usual (a message says so if verb > 0).
	void initialise(bool slurm_array_option, const FileName &fn_out_dir, int verb);

	// Contiguous part [first, last] of n items for this task (all items if not active)
	void block(long n, long &first, long &last) const;
	bool inBlock(long i, long n) const;

	// Print which part of the input this task processes (items: e.g. "micrographs")
	void printBlock(long n, long nr_to_do, const std::string &items) const;

	// Called by one process of each task (the MPI leader) when its part is done. Returns true for exactly one task,
	// the last to finish, which must then write the joined output (outputs: their description, for messages), and
	// call cleanup() afterwards. The other tasks no longer report to the pipeline (pipeline_control_outputname = "").
	// extra_lines are stored in the task's marker; the last task gets those of all tasks (in task order).
	bool taskFinished(long nr_done, const std::string &items, const std::string &outputs,
	                  const std::vector<std::string> &extra_lines = std::vector<std::string>(),
	                  std::vector<std::string> *all_extra_lines = NULL);

	// MPI followers in an array task: only the task's leader reports to the pipeline
	void followerDone() const;

	// After the joined output: remove the markers of this array run, and of earlier array runs of this job that
	// were stopped before all tasks finished
	void cleanup() const;
};

#endif /* SLURM_ARRAY_H_ */
