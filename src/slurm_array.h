/***************************************************************************
 *
 * SLURM job arrays for jobs that process micrographs (or movies) independently: every array task processes one
 * contiguous part of the items that are still to be done, and the last task to finish writes the joined output files
 * and reports the end of the job to the pipeline (RELION_JOB_EXIT_SUCCESS). Used through --slurm_array.
 *
 * The first task to start stores the list of unfinished items in <job>/.slurm_array_<SLURM_ARRAY_JOB_ID>/todo, and
 * all tasks divide that stored list, so that they agree on the division even if some start after others have already
 * processed items. Continuing a job thus divides only the remaining items, evenly over all tasks.
 *
 * Tasks write a marker file <job>/.slurm_array_<SLURM_ARRAY_JOB_ID>/task<k>.done when their part is done. The task
 * that finds all markers claims the output with an exclusively created file (O_CREAT|O_EXCL), so that exactly one
 * task writes it even if several finish at the same time. A task that is stopped (wall time, scancel, error) never
 * writes its marker, so the job is not reported as finished; the SLURM template marks it as failed, and continuing
 * the job (--only_do_unfinished) processes the remaining micrographs.
 *
 * Progress: every process writes the number of items it has done to <dir>/progress.<task>.<rank> (at most every 10 s),
 * and the first process of the lowest-numbered task that is still running shows one progress bar for all tasks: the
 * items done by all of them, and the time from the start of the first task until the predicted end (from the current
 * rate of the running processes). When that task has finished its part, the next one continues the bar; the process
 * that completes the last item of the job ends it.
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
	long n_all, n_todo, n_mine; // set by part(): items in the input, still to be done when the array started, and for this task
	long n_block;               // set by part(): this task's part of the stored list (n_mine, plus items done since it was stored)

	SlurmArray(): requested(false), active(false), task(0), count(1), start(time(NULL)), n_all(0), n_todo(0), n_mine(0), n_block(0),
		bar_std(false), bar_on(false), bar_finished(false), bar_line_open(false), bar_rank(0), bar_items(0), bar_total(0),
		bar_offset(0), bar_start(0), bar_last(0) {}

	// Read SLURM_ARRAY_TASK_ID/COUNT/MIN and SLURM_ARRAY_JOB_ID. Outside a SLURM array job, everything is processed
	// as usual (a message says so if verb > 0).
	void initialise(bool slurm_array_option, const FileName &fn_out_dir, int verb);

	// The items this task processes. todo: indices (into the input list of n items) of the items that this process
	// found still to be done. Returns this task's contiguous part of the list stored by the first task (see above),
	// without items that are done by now; all of todo if not active. Call from every process of every task.
	std::vector<long> part(const std::vector<long> &todo, long n);

	// Print which part of the input this task processes (items: e.g. "micrographs")
	void printPart(const std::string &items) const;

	// Called by one process of each task (the MPI leader) when its part is done. Returns true for exactly one task,
	// the last to finish, which must then write the joined output (outputs: their description, for messages), and
	// call cleanup() afterwards. The other tasks no longer report to the pipeline (pipeline_control_outputname = "").
	// extra_lines are stored in the task's marker; the last task gets those of all tasks (in task order).
	bool taskFinished(long nr_done, const std::string &items, const std::string &outputs,
	                  const std::vector<std::string> &extra_lines = std::vector<std::string>(),
	                  std::vector<std::string> *all_extra_lines = NULL);

	// MPI followers in an array task: only the task's leader reports to the pipeline
	void followerDone() const;

	// Progress bar, instead of init_progress_bar(n_items) and progress_bar(done) in the loop over this process's
	// n_items items (every process calls these, also those with verb 0; done counts this process's items). In an
	// active array: the progress bar of all tasks (see above), of n_total items (default: n_todo from part(), with
	// the items done since the list was stored counted as done); finished: this process has done all its items.
	// Otherwise init_progress_bar and progress_bar if verb > 0.
	void initProgressBar(long n_items, int verb, int rank = 0, long n_total = -1);

	// Before a message: if stdout is a file that does not end with a newline (e.g. another task's progress bar), start
	// a new line
	static void ownLine();
	void progressBar(long done, bool finished = false);

	// After the joined output: remove the markers of this array run, and of earlier array runs of this job that
	// were stopped before all tasks finished
	void cleanup() const;

	// Dynamic division, for jobs with a stage that needs the results of all items of an earlier stage (polishing:
	// the B-factors need the motion of all B-factor micrographs). Every process (of every task) takes blocks of a
	// stage's list one at a time, so that tasks that start late, or are slower, take fewer blocks, and the tasks that
	// wait for the end of a stage take the blocks nobody has started.

	// The list of a stage: stored by the first process, as in part(), from its todo (indices into n items)
	std::vector<long> sharedList(const std::string &stage, const std::vector<long> &todo, long n);

	// Take block b of a stage (an exclusively created file): false if another process of this array run has it
	bool claimBlock(const std::string &stage, long b) const;

	// Record that this process (rank within its task) has finished block b, and count the finished blocks of a
	// stage (of all processes)
	void blockDone(const std::string &stage, long b, int rank) const;
	long countBlocksDone(const std::string &stage) const;

private:
	bool bar_std, bar_on, bar_finished, bar_line_open;
	int bar_rank;
	long bar_items, bar_total, bar_offset;
	time_t bar_start, bar_last;
	void writeProgress(long done, bool finished) const;
};

#endif /* SLURM_ARRAY_H_ */
