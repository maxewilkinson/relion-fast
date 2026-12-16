#include "src/slurm_array.h"
#include "src/error.h"
#include "src/strings.h"
#include "src/pipeline_control.h"
#include "src/time.h"
#include <sys/stat.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <glob.h>
#include <set>

void SlurmArray::initialise(bool slurm_array_option, const FileName &fn_out_dir, int verb)
{
	requested = slurm_array_option;
	active = false;
	task = 0;
	count = 1;
	start = time(NULL);
	fn_out = fn_out_dir;
	if (fn_out != "" && fn_out[fn_out.length() - 1] != '/') fn_out += "/";
	if (!requested) return;

	const char *task_id = getenv("SLURM_ARRAY_TASK_ID");
	const char *task_count = getenv("SLURM_ARRAY_TASK_COUNT");
	const char *task_min = getenv("SLURM_ARRAY_TASK_MIN");
	const char *array_job = getenv("SLURM_ARRAY_JOB_ID");
	if (task_id == NULL || task_count == NULL || array_job == NULL)
	{
		if (verb > 0)
			std::cout << " --slurm_array: not running in a SLURM array job; processing everything." << std::endl;
		return;
	}
	count = textToInteger(task_count);
	task = textToInteger(task_id) - (task_min != NULL ? textToInteger(task_min) : 0);
	job_id = array_job;
	if (count < 1 || task < 0 || task >= count)
		REPORT_ERROR("--slurm_array: unexpected SLURM_ARRAY_TASK_ID " + std::string(task_id) + " for SLURM_ARRAY_TASK_COUNT " +
				task_count + " (use consecutive task ids, e.g. --array=0-" + integerToString(count - 1) + ")");
	active = (count > 1);
	if (!active) { task = 0; count = 1; }
}

// Contiguous part [first, last] of n items for this task
static void taskBlock(long n, int task, int count, long &first, long &last)
{
	first = (n * task) / count;
	last = (n * (task + 1)) / count - 1;
}

// The stored list: a line "<n> <number of items>", the item indices (one per line) and a line "end"
static bool readTodoList(const FileName &fn, long n, std::vector<long> &list)
{
	list.clear();
	std::ifstream fh(fn.c_str());
	if (!fh) return false;
	long n_file, nr;
	if (!(fh >> n_file >> nr) || n_file != n || nr < 0 || nr > n) return false;
	list.resize(nr);
	for (long i = 0; i < nr; i++)
		if (!(fh >> list[i]) || list[i] < 0 || list[i] >= n) { list.clear(); return false; }
	std::string end;
	if (!(fh >> end) || end != "end") { list.clear(); return false; }
	return true;
}

// The list stored in fn_list, or else todo stored there (the first process to store its list wins); false if no
// list can be shared
static bool storeOrReadList(const FileName &fn_list, const std::vector<long> &todo, long n, std::vector<long> &list)
{
	bool have_list = readTodoList(fn_list, n, list);
	if (!have_list)
	{
		// Write this process's list to a file of its own and link it to fn_list: the link fails if another process
		// was first, and a linked list is always complete
		char host[256] = {0};
		gethostname(host, sizeof(host) - 1);
		const FileName fn_tmp = fn_list + "." + host + "." + integerToString(getpid());
		FILE *fh = fopen(fn_tmp.c_str(), "w");
		if (fh != NULL)
		{
			fprintf(fh, "%ld %ld\n", n, (long)todo.size());
			for (size_t i = 0; i < todo.size(); i++)
				fprintf(fh, "%ld\n", todo[i]);
			fprintf(fh, "end\n");
			fflush(fh);
			fsync(fileno(fh));
			const bool written = !ferror(fh);
			fclose(fh);
			if (written && link(fn_tmp.c_str(), fn_list.c_str()) != 0 && errno != EEXIST)
				std::cerr << " WARNING: --slurm_array cannot link " << fn_tmp << " to " << fn_list << ": " << strerror(errno) << std::endl;
			remove(fn_tmp.c_str());
		}
		have_list = readTodoList(fn_list, n, list);
	}
	return have_list;
}

std::vector<long> SlurmArray::part(const std::vector<long> &todo, long n)
{
	n_all = n;
	n_todo = n_mine = n_block = todo.size();
	if (!active) return todo;

	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	mktree(dir);
	std::vector<long> list;
	const bool have_list = storeOrReadList(dir + "todo", todo, n, list);

	std::vector<bool> is_todo(n, false);
	for (size_t i = 0; i < todo.size(); i++)
		if (todo[i] >= 0 && todo[i] < n) is_todo[todo[i]] = true;
	std::vector<long> mine;
	long first, last;
	if (have_list)
	{
		n_todo = list.size();
		taskBlock(n_todo, task, count, first, last);
		n_block = last - first + 1;
		for (long j = first; j <= last; j++)
			if (is_todo[list[j]]) mine.push_back(list[j]); // (not if done since the list was stored)
	}
	else
	{
		// No shared list (e.g. a file system without hard links): a contiguous part of the whole input
		std::cerr << " WARNING: --slurm_array cannot share the list of unfinished items in " << dir
		          << "; each task takes a fixed part of the whole input list instead." << std::endl;
		taskBlock(n, task, count, first, last);
		for (size_t i = 0; i < todo.size(); i++)
			if (todo[i] >= first && todo[i] <= last) mine.push_back(todo[i]);
	}
	n_mine = mine.size();
	if (!have_list) n_block = n_mine;
	return mine;
}

void SlurmArray::ownLine()
{
	std::cout.flush();
	fflush(stdout);
	struct stat sb;
	if (fstat(STDOUT_FILENO, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size == 0) return;
	const int fd = open("/proc/self/fd/1", O_RDONLY);
	if (fd < 0) return;
	char c = '\n';
	const bool got = pread(fd, &c, 1, sb.st_size - 1) == 1;
	close(fd);
	if (got && c != '\n')
	{
		std::cout << std::endl;
	}
}

void SlurmArray::printPart(const std::string &items) const
{
	if (!active) return;
	ownLine();
	std::cout << " SLURM array job " << job_id << ", task " << task + 1 << " of " << count << ": " << n_mine << " of the "
	          << n_todo << " " << items;
	if (n_todo < n_all) std::cout << " still to be done (" << n_all << " in total)";
	std::cout << std::endl;
}

bool SlurmArray::taskFinished(long nr_done, const std::string &items, const std::string &outputs,
		const std::vector<std::string> &extra_lines, std::vector<std::string> *all_extra_lines)
{
	if (!active) return true;
	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	mktree(dir);
	char host[256] = {0};
	gethostname(host, sizeof(host) - 1);
	const double seconds = difftime(time(NULL), start);
	const FileName fn_marker = dir + "task" + integerToString(task) + ".done";
	{
		FILE *fh = fopen(fn_marker.c_str(), "w");
		if (fh == NULL) REPORT_ERROR("Cannot write " + fn_marker);
		fprintf(fh, "%s %ld %s %.0f s\n", host, nr_done, items.c_str(), seconds);
		for (size_t i = 0; i < extra_lines.size(); i++)
			fprintf(fh, "%s\n", extra_lines[i].c_str());
		fflush(fh);
		fsync(fileno(fh));
		fclose(fh);
	}
	ownLine();
	std::cout << " SLURM array task " << task + 1 << " of " << count << " has processed " << nr_done << " " << items
	          << " in " << seconds << " s on " << host << std::endl;

	int nr_finished = 0;
	for (int i = 0; i < count; i++)
		if (exists(dir + "task" + integerToString(i) + ".done")) nr_finished++;
	if (nr_finished < count)
	{
		std::cout << " " << nr_finished << " of " << count << " array tasks have finished; the last one writes "
		          << outputs << std::endl;
		pipeline_control_outputname = "";
		return false;
	}
	const int fd = open((dir + "write_output").c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
	if (fd < 0)
	{
		pipeline_control_outputname = "";
		return false; // another task that finished at the same time writes the output
	}
	close(fd);
	ownLine();
	std::cout << " All " << count << " array tasks have finished; writing " << outputs << " ..." << std::endl;

	if (all_extra_lines != NULL) all_extra_lines->clear();
	for (int i = 0; i < count; i++)
	{
		std::ifstream fh((dir + "task" + integerToString(i) + ".done").c_str());
		std::string line;
		std::getline(fh, line); // host, number processed, time
		// (also printed here: lines that tasks on several nodes append to run.out at the same time can be lost)
		std::cout << "  task " << i + 1 << ": " << line << std::endl;
		while (std::getline(fh, line))
			if (all_extra_lines != NULL && line != "") all_extra_lines->push_back(line);
	}
	return true;
}

void SlurmArray::followerDone() const
{
	if (active) pipeline_control_outputname = "";
}

void SlurmArray::cleanup() const
{
	if (!active) return;
	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	for (int i = 0; i < count; i++)
		remove((dir + "task" + integerToString(i) + ".done").c_str());
	remove((dir + "write_output").c_str());
	rmdir(dir.c_str());
	glob_t g;
	if (glob((fn_out + ".slurm_array_*/*").c_str(), 0, NULL, &g) == 0)
		for (size_t i = 0; i < g.gl_pathc; i++)
			remove(g.gl_pathv[i]);
	globfree(&g);
	if (glob((fn_out + ".slurm_array_*").c_str(), GLOB_ONLYDIR, NULL, &g) == 0)
		for (size_t i = 0; i < g.gl_pathc; i++)
			rmdir(g.gl_pathv[i]);
	globfree(&g);
}

std::vector<long> SlurmArray::sharedList(const std::string &stage, const std::vector<long> &todo, long n)
{
	if (!active) return todo;
	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	mktree(dir);
	std::vector<long> list;
	if (!storeOrReadList(dir + stage + ".list", todo, n, list))
		REPORT_ERROR("--slurm_array: cannot share the list of unfinished items in " + dir + " (this needs hard links)");
	return list;
}

bool SlurmArray::claimBlock(const std::string &stage, long b) const
{
	if (!active) return true;
	const FileName fn = fn_out + ".slurm_array_" + job_id + "/" + stage + ".claim." + integerToString(b);
	const int fd = open(fn.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
	if (fd < 0)
	{
		if (errno == EEXIST) return false;
		REPORT_ERROR("--slurm_array: cannot create " + fn + ": " + strerror(errno));
	}
	close(fd);
	return true;
}

void SlurmArray::blockDone(const std::string &stage, long b, int rank) const
{
	if (!active) return;
	const FileName fn = fn_out + ".slurm_array_" + job_id + "/" + stage + ".done." + integerToString(task) + "." + integerToString(rank);
	FILE *fh = fopen(fn.c_str(), "a");
	if (fh == NULL) REPORT_ERROR("--slurm_array: cannot write " + fn);
	fprintf(fh, "%ld\n", b);
	fflush(fh);
	fsync(fileno(fh));
	fclose(fh);
}

long SlurmArray::countBlocksDone(const std::string &stage) const
{
	if (!active) return 0;
	std::set<long> done;
	glob_t g;
	if (glob((fn_out + ".slurm_array_" + job_id + "/" + stage + ".done.*").c_str(), 0, NULL, &g) == 0)
	{
		for (size_t i = 0; i < g.gl_pathc; i++)
		{
			std::ifstream fh(g.gl_pathv[i]);
			long b;
			while (fh >> b) done.insert(b);
		}
	}
	globfree(&g);
	return done.size();
}

void SlurmArray::initProgressBar(long n_items, int verb, int rank, long n_total)
{
	bar_on = active;
	bar_std = !active && verb > 0;
	bar_finished = bar_line_open = false;
	bar_items = n_items;
	if (!active)
	{
		if (bar_std) init_progress_bar(n_items);
		return;
	}
	bar_rank = rank;
	bar_total = (n_total >= 0) ? n_total : n_todo;
	// the items of this task's part that were done since the list was stored (counted once, by the first process)
	bar_offset = (n_total < 0 && rank == 0) ? std::max(0L, n_block - n_mine) : 0;
	bar_start = time(NULL);
	bar_last = 0;
	mktree(fn_out + ".slurm_array_" + job_id);
	progressBar(0);
}

void SlurmArray::writeProgress(long done, bool finished) const
{
	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	const std::string name = "progress." + integerToString(task) + "." + integerToString(bar_rank);
	const FileName fn_tmp = dir + "tmp." + name, fn = dir + name;
	FILE *fh = fopen(fn_tmp.c_str(), "w");
	if (fh == NULL) return; // (progress only)
	fprintf(fh, "%ld %d %ld\n", done, finished ? 1 : 0, (long)bar_start);
	fclose(fh);
	rename(fn_tmp.c_str(), fn.c_str());
}

// The bar of progress_bar (src/time.cpp) for done of total items, t1 s elapsed, t2 s in total; ends the line if final
static void printArrayBar(long t1, long t2, long done, long total, bool final)
{
	if (total <= 0) return;
	done = std::min(done, total);
	if (t2 > 3600)
		fprintf(stdout, "\r%3.2f/%3.2f %s ", t1 / 3600.f, t2 / 3600.f, "hrs");
	else if (t2 > 60)
		fprintf(stdout, "\r%3.2f/%3.2f %s ", t1 / 60.f, t2 / 60.f, "min");
	else
		fprintf(stdout, "\r%4u/%4u %s ", (int)t1, (int)t2, "sec");
	int i = (int)(60 * (float)done / total);
	while (i--) fprintf(stdout, ".");
	fprintf(stdout, "~~(,_,\">");
	if (final)
		fprintf(stdout, " yum!\n");
	else
	{
		i = (int)(60 * (float)(total - done) / total);
		const char *cheese = (i >= 3) ? "[oo]" : (i == 2) ? "oo]" : (i == 1) ? "o]" : "]";
		while (i-- > 3) fprintf(stdout, " ");
		fprintf(stdout, "%s", cheese);
	}
	fflush(stdout);
}

void SlurmArray::progressBar(long done, bool finished)
{
	if (!bar_on)
	{
		if (bar_std) progress_bar(done);
		return;
	}
	if (bar_finished) return;
	finished = finished || done >= bar_items;
	const time_t now = time(NULL);
	if (!finished && bar_last != 0 && difftime(now, bar_last) < 10.0) return;
	bar_last = now;
	bar_finished = finished;
	writeProgress(done + bar_offset, finished);

	// All processes' counts. The bar is shown by the first process of the lowest-numbered task that is running (its
	// file was written in the last 20 min and it has not finished). Predicted end: the items still to be done at the
	// current rate of the running processes.
	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	long sum = 0;
	time_t t0 = bar_start;
	double rate = 0;
	int shower = count;
	glob_t g;
	if (glob((dir + "progress.*").c_str(), 0, NULL, &g) == 0)
	{
		for (size_t i = 0; i < g.gl_pathc; i++)
		{
			int k = -1, r = -1;
			const char *base = strrchr(g.gl_pathv[i], '/');
			if (base == NULL || sscanf(base + 1, "progress.%d.%d", &k, &r) != 2) continue;
			FILE *fh = fopen(g.gl_pathv[i], "r");
			if (fh == NULL) continue;
			long d = 0, st = 0;
			int fin = 0;
			const bool ok = fscanf(fh, "%ld %d %ld", &d, &fin, &st) == 3;
			fclose(fh);
			if (!ok) continue;
			sum += d;
			if (st > 0) t0 = std::min(t0, (time_t)st);
			struct stat sb;
			const bool fresh = stat(g.gl_pathv[i], &sb) == 0 && difftime(now, sb.st_mtime) < 1200.0;
			if (!fin && fresh)
			{
				if (now > st) rate += d / difftime(now, (time_t)st);
				if (r == 0) shower = std::min(shower, k);
			}
		}
	}
	globfree(&g);

	const long t1 = (long)difftime(now, t0);
	const long remaining = bar_total - sum;
	long t2 = t1;
	if (remaining > 0)
		t2 = (rate > 0) ? t1 + (long)(remaining / rate) : (sum > 0 ? (long)((double)t1 * bar_total / sum) : 0);

	if (remaining <= 0)
	{
		// the process that completes the last item ends the bar (once)
		const int fd = open((dir + "bar_end").c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
		if (fd >= 0)
		{
			close(fd);
			printArrayBar(t1, t1, bar_total, bar_total, true);
		}
		else if (bar_line_open)
			fprintf(stdout, "\n");
		bar_line_open = false;
	}
	else if (bar_rank == 0 && shower == task && !finished)
	{
		if (sum > 0) printArrayBar(t1, t2, sum, bar_total, false);
		bar_line_open = (sum > 0);
	}
	else if (bar_line_open)
	{
		// this task has finished its part (or another one shows the bar now): leave the current state on its line
		printArrayBar(t1, t2, sum, bar_total, false);
		fprintf(stdout, "\n");
		fflush(stdout);
		bar_line_open = false;
	}
}
