/***************************************************************************
 *
 * Import of cryoSPARC particles (.cs files) as a RELION particles STAR file: see cryosparc_import.h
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
 ***************************************************************************/

#include "src/cryosparc_import.h"
#include "src/euler.h"
#include "src/fftw.h"
#include "src/image.h"
#include "src/time.h"
#include "src/float16.h"
#include "src/jaz/math/Zernike.h"
#include <src/jaz/single_particle/obs_model.h>
#include <algorithm>
#include <omp.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <unordered_set>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// ---------------------------------------------------------------- .cs files

void CsFile::readHeader(const std::string &fn_in)
{
	fn = fn_in;
	std::ifstream in(fn.c_str(), std::ios::binary);
	if (!in) REPORT_ERROR("Cannot read " + fn);

	unsigned char magic[12];
	in.read((char *)magic, 12);
	if (in.gcount() == 12 && memcmp(magic, "\x93" "CSDAT", 6) == 0)
		REPORT_ERROR(fn + " is in cryoSPARC's CSDAT format, which is not supported. Please export the particles from cryoSPARC (\"Export\" in the job's outputs) and import that .cs file.");
	if (in.gcount() != 12 || memcmp(magic, "\x93NUMPY", 6) != 0)
		REPORT_ERROR(fn + " is not a cryoSPARC .cs file.");

	size_t length;
	if (magic[6] == 1)
	{
		length = magic[8] + 256 * (size_t)magic[9];
		header_size = 10 + length;
	}
	else
	{
		length = magic[8] + 256 * ((size_t)magic[9] + 256 * ((size_t)magic[10] + 256 * (size_t)magic[11]));
		header_size = 12 + length;
	}
	in.seekg(header_size - length);
	std::string header(length, ' ');
	in.read(&header[0], length);
	if (in.gcount() != (std::streamsize)length) REPORT_ERROR(fn + " is truncated.");

	// The header is a Python dictionary:
	// {'descr': [('uid', '<u8'), ('blob/path', '|S54'), ('blob/shape', '<u4', (2,)), ...], 'fortran_order': False, 'shape': (1234,), }
	const std::string error = fn + " has an unexpected header.";
	size_t pos = header.find("'descr'");
	if (pos != std::string::npos) pos = header.find('[', pos);
	if (pos == std::string::npos) REPORT_ERROR(error);
	pos++;

	auto skip = [&](const char *chars) { while (pos < length && strchr(chars, header[pos]) != NULL) pos++; };
	auto quoted = [&]() -> std::string
	{
		skip(" \n");
		if (pos >= length || (header[pos] != '\'' && header[pos] != '"')) REPORT_ERROR(error);
		const size_t end = header.find(header[pos], pos + 1);
		if (end == std::string::npos) REPORT_ERROR(error);
		const std::string text = header.substr(pos + 1, end - pos - 1);
		pos = end + 1;
		return text;
	};
	auto tuple = [&]() -> std::vector<size_t>
	{
		std::vector<size_t> numbers;
		const size_t end = header.find(')', pos);
		if (pos >= length || header[pos] != '(' || end == std::string::npos) REPORT_ERROR(error);
		pos++;
		while (pos < end)
		{
			skip(" ,");
			if (pos >= end) break;
			if (!isdigit(header[pos])) REPORT_ERROR(error);
			size_t number = 0;
			while (isdigit(header[pos])) number = 10 * number + (header[pos++] - '0');
			numbers.push_back(number);
		}
		pos = end + 1;
		return numbers;
	};

	fields.clear();
	row_size = 0;
	while (true)
	{
		skip(" ,\n");
		if (pos >= length) REPORT_ERROR(error);
		if (header[pos] == ']') break;
		if (header[pos++] != '(') REPORT_ERROR(error);

		const std::string name = quoted();
		skip(" ,");
		std::string type = quoted();
		Field field;
		if (type.size() > 0 && type[0] == '>') REPORT_ERROR(fn + " is big-endian.");
		if (type.size() > 0 && strchr("<|=", type[0]) != NULL) type = type.substr(1);
		if (type.size() < 2 || strchr("fuibSU", type[0]) == NULL) REPORT_ERROR(fn + " has a field of unknown type " + type + ": " + name);
		field.kind = type[0];
		field.size = textToInteger(type.substr(1)) * ((type[0] == 'U') ? 4 : 1);
		field.count = 1;
		skip(" ,");
		if (pos < length && header[pos] == '(')
		{
			for (size_t dim : tuple())
			{
				field.shape.push_back(dim);
				field.count *= dim;
			}
		}
		skip(" ,");
		if (pos >= length || header[pos++] != ')') REPORT_ERROR(error);
		field.offset = row_size;
		row_size += (size_t)field.size * field.count;
		fields[name] = field;
	}

	pos = header.find("'shape'");
	if (pos != std::string::npos) pos = header.find('(', pos);
	if (pos == std::string::npos) REPORT_ERROR(error);
	const std::vector<size_t> shape = tuple();
	if (shape.size() != 1) REPORT_ERROR(error);
	nr_rows = shape[0];
}

void CsFile::readData()
{
	std::ifstream in(fn.c_str(), std::ios::binary);
	data.resize(nr_rows * row_size);
	in.seekg(header_size);
	in.read(data.data(), data.size());
	if (!in || in.gcount() != (std::streamsize)data.size()) REPORT_ERROR(fn + " is truncated.");
}

const CsFile::Field *CsFile::find(const std::string &name) const
{
	auto it = fields.find(name);
	return (it == fields.end()) ? NULL : &it->second;
}

template <typename T>
static inline T readAs(const char *address)
{
	T value;
	memcpy(&value, address, sizeof(T));
	return value;
}

double CsFile::getDouble(const Field *field, size_t row, int element) const
{
	const char *address = &data[row * row_size + field->offset + (size_t)element * field->size];
	if (field->kind == 'f' && field->size == 4) return readAs<float>(address);
	if (field->kind == 'f' && field->size == 8) return readAs<double>(address);
	if (field->kind == 'i')
	{
		if (field->size == 1) return readAs<int8_t>(address);
		if (field->size == 2) return readAs<int16_t>(address);
		if (field->size == 4) return readAs<int32_t>(address);
		if (field->size == 8) return readAs<int64_t>(address);
	}
	return getUnsigned(field, row, element);
}

unsigned long long CsFile::getUnsigned(const Field *field, size_t row, int element) const
{
	const char *address = &data[row * row_size + field->offset + (size_t)element * field->size];
	if (field->kind == 'u' || field->kind == 'b' || field->kind == 'i')
	{
		if (field->size == 1) return readAs<uint8_t>(address);
		if (field->size == 2) return readAs<uint16_t>(address);
		if (field->size == 4) return readAs<uint32_t>(address);
		if (field->size == 8) return readAs<uint64_t>(address);
	}
	REPORT_ERROR(fn + " has a field of an unexpected type.");
	return 0;
}

std::string CsFile::getString(const Field *field, size_t row) const
{
	if (field->kind != 'S') REPORT_ERROR(fn + " has a field of an unexpected type.");
	const char *address = &data[row * row_size + field->offset];
	return std::string(address, strnlen(address, field->size));
}

// ------------------------------------------------------------------ helpers

static bool isSpecial(const std::string &path) { return path.size() > 0 && path[0] == '>'; } // relative to an exported .cs file

static std::string directoryOf(const std::string &path)
{
	const size_t pos = path.rfind('/');
	return (pos == std::string::npos) ? "." : (pos == 0) ? "/" : path.substr(0, pos);
}

static std::string baseOf(const std::string &path)
{
	const size_t pos = path.rfind('/');
	return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

// Name of a micrograph without directory and extension, and (tight = false) without what cryoSPARC and other programs
// add to the name of the movie: 000927106557201289192_movie_patch_aligned_doseweighted.mrc -> movie
static std::string getMicrographKey(const std::string &path, bool tight)
{
	std::string key = baseOf(path);
	const size_t dot = key.rfind('.');
	if (dot != std::string::npos && dot > 0) key = key.substr(0, dot);
	if (tight) return key;

	while (true)
	{
		size_t nr_digits = 0;
		while (nr_digits < key.size() && isdigit(key[nr_digits])) nr_digits++;
		if (nr_digits < 15 || nr_digits + 1 >= key.size() || key[nr_digits] != '_') break;
		key = key.substr(nr_digits + 1);
	}

	const char *suffixes[] = {"_patch_aligned_doseweighted", "_patch_aligned", "_rigid_aligned", "_doseweighted", "_aligned", "_noDW", "_DW"};
	bool changed = true;
	while (changed)
	{
		changed = false;
		for (const char *suffix : suffixes)
		{
			const size_t n = strlen(suffix);
			if (key.size() > n && key.compare(key.size() - n, n, suffix) == 0)
			{
				key = key.substr(0, key.size() - n);
				changed = true;
			}
		}
	}
	return key;
}

static std::string percentage(double part, double all)
{
	char text[30];
	snprintf(text, 30, "%.1f%%", (all > 0.) ? 100. * part / all : 0.);
	return text;
}

static RFLOAT wrapAngle(RFLOAT angle)
{
	while (angle > 180.) angle -= 360.;
	while (angle <= -180.) angle += 360.;
	return angle;
}

static void negateValue(MetaDataTable &MD, EMDLabel label, long int i)
{
	RFLOAT val;
	if (MD.containsLabel(label) && MD.getValue(label, val, i))
		MD.setValue(label, -val, i);
}

// Convert the orientations, offsets and CTF parameters of particles to those of their images mirrored in Y
static void flipAlignmentsY(MetaDataTable &MDpart, MetaDataTable &MDopt, bool is_3d)
{
	// The mirrored image of a projection is the projection of the same map from the opposite side: with the rotation
	// matrix A, I(x,-y) has the rotation matrix diag(1,-1,-1) A = A(rot + 180, 180 - tilt, -psi).
	// 2D alignments have no direction: only their in-plane rotation is mirrored.
	for (long int i = 0; i < MDpart.numberOfObjects(); i++)
	{
		RFLOAT val;
		if (is_3d && MDpart.getValue(EMDL_ORIENT_ROT, val, i)) MDpart.setValue(EMDL_ORIENT_ROT, wrapAngle(val + 180.), i);
		if (is_3d && MDpart.getValue(EMDL_ORIENT_TILT, val, i)) MDpart.setValue(EMDL_ORIENT_TILT, wrapAngle(180. - val), i);
		negateValue(MDpart, EMDL_ORIENT_PSI, i);
		negateValue(MDpart, EMDL_ORIENT_PSI_PRIOR, i); // (the tilt prior is 90 degrees)
		negateValue(MDpart, EMDL_ORIENT_ORIGIN_Y_ANGSTROM, i);
		negateValue(MDpart, EMDL_CTF_DEFOCUS_ANGLE, i);
	}
	// Aberrations: terms with sin(|m| phi) change sign, and so do the off-diagonal elements of the magnification matrix
	for (long int g = 0; g < MDopt.numberOfObjects(); g++)
	{
		negateValue(MDopt, EMDL_IMAGE_BEAMTILT_Y, g);
		for (int odd = 0; odd < 2; odd++)
		{
			const EMDLabel label = (odd) ? EMDL_IMAGE_ODD_ZERNIKE_COEFFS : EMDL_IMAGE_EVEN_ZERNIKE_COEFFS;
			std::vector<double> coeffs;
			if (!MDopt.containsLabel(label) || !MDopt.getValue(label, coeffs, g)) continue;
			for (int i = 0; i < (int)coeffs.size(); i++)
			{
				int m, n;
				if (odd) Zernike::oddIndexToMN(i, m, n);
				else Zernike::evenIndexToMN(i, m, n);
				if (m < 0) coeffs[i] = -coeffs[i];
			}
			MDopt.setValue(label, coeffs, g);
		}
		negateValue(MDopt, EMDL_IMAGE_MAG_MATRIX_01, g);
		negateValue(MDopt, EMDL_IMAGE_MAG_MATRIX_10, g);
	}
}

// -------------------------------------------------------------------- input

CryosparcImporter::Column CryosparcImporter::findIn(size_t ifile, const std::string &name) const
{
	Column column;
	const CsFile::Field *field = files[ifile].find(name);
	if (field != NULL)
	{
		column.file = &files[ifile];
		column.field = field;
		column.rows = (file_rows[ifile].empty()) ? NULL : &file_rows[ifile];
	}
	return column;
}

CryosparcImporter::Column CryosparcImporter::find(const std::string &name) const
{
	for (size_t ifile = 0; ifile < files.size(); ifile++)
	{
		Column column = findIn(ifile, name);
		if (column) return column;
	}
	return Column();
}

// Find the rows of the particles in another file. Returns false if some particles are missing
bool CryosparcImporter::joinByUid(CsFile &file, std::vector<size_t> &rows, size_t &nr_missing) const
{
	const CsFile &main = files[0];
	const CsFile::Field *uid = main.find("uid"), *other_uid = file.find("uid");
	if (uid == NULL || other_uid == NULL) REPORT_ERROR("No uid field in " + ((uid == NULL) ? main.fn : file.fn));

	rows.clear();
	nr_missing = 0;

	bool is_same = (file.nr_rows >= main.nr_rows);
	for (size_t i = 0; i < main.nr_rows && is_same; i++)
		is_same = (main.getUnsigned(uid, i) == file.getUnsigned(other_uid, i));
	if (is_same) return true;

	std::unordered_map<unsigned long long, size_t> row_of_uid;
	row_of_uid.reserve(file.nr_rows);
	for (size_t i = 0; i < file.nr_rows; i++)
		row_of_uid[file.getUnsigned(other_uid, i)] = i;

	rows.resize(main.nr_rows, 0);
	for (size_t i = 0; i < main.nr_rows; i++)
	{
		auto it = row_of_uid.find(main.getUnsigned(uid, i));
		if (it == row_of_uid.end()) nr_missing++;
		else rows[i] = it->second;
	}
	return nr_missing == 0;
}

void CryosparcImporter::readInput()
{
	files.clear();
	file_rows.clear();
	files.push_back(CsFile());
	file_rows.push_back(std::vector<size_t>());
	files[0].readHeader(fn_cs);
	files[0].readData();
	nr_parts = files[0].nr_rows;
	std::cout << " + " << fn_cs << ": " << nr_parts << " particles" << std::endl;
	if (nr_parts == 0) REPORT_ERROR("There are no particles in " + fn_cs);

	// Refinements write a particles file for every iteration, the first ones with a part of the particles
	const std::string base = baseOf(fn_cs), suffix = "_particles.cs";
	if (base.size() > suffix.size() && base.compare(base.size() - suffix.size(), suffix.size(), suffix) == 0)
	{
		const std::string root = base.substr(0, base.size() - suffix.size());
		size_t digits = root.size();
		while (digits > 0 && isdigit(root[digits-1])) digits--;
		if (digits > 1 && digits < root.size() && root[digits-1] == '_')
		{
			std::vector<FileName> others;
			FileName(directoryOf(fn_cs) + "/" + root.substr(0, digits) + "*" + suffix).globFiles(others);
			std::string last = root.substr(digits);
			for (const FileName &other : others)
			{
				const std::string other_base = baseOf(other);
				const std::string number = other_base.substr(digits, other_base.size() - suffix.size() - digits);
				if (number.find_first_not_of("0123456789") == std::string::npos && number.size() == last.size() && number > last) last = number;
			}
			if (last != root.substr(digits))
				std::cout << " + WARNING: this is not the last iteration of this job: there is also " << root.substr(0, digits) << last << suffix << std::endl;
		}
	}

	std::vector<FileName> fns;
	const bool find_passthrough = (fn_passthrough == "");
	if (find_passthrough)
	{
		FileName(directoryOf(fn_cs) + "/*passthrough_particles*.cs").globFiles(fns);
	}
	else
	{
		std::string list = fn_passthrough;
		std::replace(list.begin(), list.end(), ',', ' ');
		std::vector<std::string> words;
		tokenize(list, words, " \t");
		for (const std::string &word : words)
		{
			std::vector<FileName> expanded;
			FileName(word).globFiles(expanded);
			if (expanded.size() == 0) REPORT_ERROR("Cannot find the passthrough file " + word);
			fns.insert(fns.end(), expanded.begin(), expanded.end());
		}
	}

	// When looking for it: start with the file with the closest number of particles that may have all of them
	std::vector<std::pair<size_t, CsFile> > candidates;
	for (const FileName &fn : fns)
	{
		CsFile file;
		file.readHeader(fn);
		if (!file.has("uid") || (find_passthrough && (file.nr_rows < nr_parts || realpath(fn) == realpath(fn_cs)))) continue;
		candidates.push_back(std::make_pair((find_passthrough) ? file.nr_rows - nr_parts : 0, file));
	}
	std::stable_sort(candidates.begin(), candidates.end(),
	                 [](const std::pair<size_t, CsFile> &a, const std::pair<size_t, CsFile> &b) { return a.first < b.first; });

	for (size_t i = 0; i < candidates.size(); i++)
	{
		CsFile &file = candidates[i].second;
		file.readData();
		std::vector<size_t> rows;
		size_t nr_missing;
		const bool has_all = joinByUid(file, rows, nr_missing);
		if (!has_all && find_passthrough) continue;
		if (!has_all)
			REPORT_ERROR(integerToString(nr_missing) + " of the " + integerToString(nr_parts) + " particles are not in the passthrough file " + file.fn);
		std::cout << " + " << file.fn << ": passthrough file" << ((find_passthrough) ? " (found automatically)" : "") << std::endl;
		files.push_back(file);
		file_rows.push_back(rows);
		if (find_passthrough) break;
	}
	if (files.size() == 1 && find_passthrough)
		std::cout << " + No passthrough file with all of these particles in " << directoryOf(fn_cs) << std::endl;
}

// Paths in .cs files are relative to the project directory
void CryosparcImporter::findProjectDirectory()
{
	Column blob = find("blob/path");
	if (!blob) REPORT_ERROR("There is no blob/path (the particle images) in the .cs file(s). Are you missing a passthrough file?");
	std::string path = blob.str(0);
	if (isSpecial(path)) path = path.substr(1);
	if (path[0] == '/') return;

	if (fn_project != "")
	{
		fn_project = realpath(fn_project);
		if (!exists(fn_project + "/" + path)) REPORT_ERROR("Cannot find " + path + " in the cryoSPARC project directory " + fn_project);
		return;
	}

	std::string dir = directoryOf(realpath(fn_cs)), dir_of_job;
	const std::string top = path.substr(0, path.find('/'));
	while (true)
	{
		if (exists(dir + "/" + path))
		{
			fn_project = dir;
			break;
		}
		if (dir_of_job == "" && exists(dir + "/" + top)) dir_of_job = dir;
		if (dir == "/" || dir == ".") break;
		dir = directoryOf(dir);
	}
	if (fn_project == "")
	{
		if (dir_of_job != "")
			REPORT_ERROR("The particle images are no longer there: " + dir_of_job + "/" + path);
		REPORT_ERROR("Cannot find the particle images (" + path + ") in any directory above " + fn_cs + ".\nIf the .cs file is not in its cryoSPARC project, please provide the project directory with --cs_project.");
	}
	std::cout << " + cryoSPARC project directory: " << fn_project << std::endl;
}

// Link a job directory of the cryoSPARC project into the output directory
void CryosparcImporter::linkDirectory(const std::string &path, std::map<std::string, bool> &links)
{
	const std::string top = path.substr(0, path.find('/'));
	if (links.count(top) > 0) return;
	links[top] = true;

	const std::string target = fn_project + "/" + top, link = fn_odir + top;
	struct stat info;
	if (lstat(link.c_str(), &info) == 0)
	{
		if (!S_ISLNK(info.st_mode)) REPORT_ERROR("Cannot make a symbolic link, because this already exists: " + link);
		if (unlink(link.c_str()) != 0) REPORT_ERROR("Cannot replace the symbolic link " + link);
	}
	if (symlink(target.c_str(), link.c_str()) != 0) REPORT_ERROR("Cannot make the symbolic link " + link);
	std::cout << " + Made a symbolic link: " << link << " -> " << target << std::endl;
}

std::string CryosparcImporter::getImagePath(const std::string &cs_path, std::map<std::string, bool> &links)
{
	const std::string path = (isSpecial(cs_path)) ? cs_path.substr(1) : cs_path;
	if (path == "" || path[0] == '/') return path;
	linkDirectory(path, links);
	return fn_odir + path;
}

// -------------------------------------------------------------- micrographs

void CryosparcImporter::readMicrographNames(std::map<std::string, bool> &links)
{
	mics.clear();
	part_mic.assign(nr_parts, -1);

	Column path = find("location/micrograph_path"), shape = find("location/micrograph_shape");
	if (!path || !shape || path.str(0) == "") return;

	std::unordered_map<std::string, int> mic_of_path;
	for (size_t i = 0; i < nr_parts; i++)
	{
		const std::string cs_path = path.str(i);
		auto it = mic_of_path.find(cs_path);
		if (it == mic_of_path.end())
		{
			Micrograph mic;
			mic.cs_path = cs_path;
			mic.imic = -1;
			mic.group = -1;
			mic.ydim = (long int)shape(i, 0);
			mic.xdim = (long int)shape(i, 1);
			if (fn_mics == "") mic.name = getImagePath(cs_path, links);
			it = mic_of_path.insert(std::make_pair(cs_path, (int)mics.size())).first;
			mics.push_back(mic);
		}
		part_mic[i] = it->second;
	}
	std::cout << " + The particles are from " << mics.size() << " micrographs" << std::endl;
}

// Assign the particles to the micrographs in a STAR file with the same names
void CryosparcImporter::matchMicrographs(const MetaDataTable &MDmics)
{
	// First try names without changes, then without prefixes and suffixes
	std::unordered_map<std::string, long int> imic_of_key[2];
	std::unordered_map<std::string, std::string> ambiguous;
	for (long int i = 0; i < MDmics.numberOfObjects(); i++)
	{
		FileName name;
		MDmics.getValue(EMDL_MICROGRAPH_NAME, name, i);
		for (int loose = 0; loose < 2; loose++)
		{
			const std::string key = getMicrographKey(name, loose == 0);
			if (!imic_of_key[loose].insert(std::make_pair(key, i)).second)
			{
				FileName other;
				MDmics.getValue(EMDL_MICROGRAPH_NAME, other, imic_of_key[loose][key]);
				ambiguous[key] = name + " and " + other;
			}
		}
	}

	size_t nr_matched = 0;
	std::string example;
	for (Micrograph &mic : mics)
	{
		for (int attempt = 0; attempt < 3 && mic.imic < 0; attempt++)
		{
			const std::string key = getMicrographKey(mic.cs_path, attempt == 0);
			auto &table = imic_of_key[(attempt == 2) ? 1 : 0];
			auto it = table.find(key);
			if (it == table.end()) continue;
			if (ambiguous.count(key) > 0)
				REPORT_ERROR("Cannot decide to which micrograph the particles of " + mic.cs_path + " belong: " + ambiguous[key]);
			mic.imic = it->second;
			MDmics.getValue(EMDL_MICROGRAPH_NAME, mic.name, mic.imic);
			MDmics.getValue(EMDL_IMAGE_OPTICS_GROUP, mic.group, mic.imic);
			mic.group--;
		}
		if (mic.imic >= 0) nr_matched++;
		else if (example == "") example = mic.cs_path;
	}

	std::cout << " + " << nr_matched << " of these " << mics.size() << " micrographs are in " << fn_mics << " (which has " << MDmics.numberOfObjects() << ")" << std::endl;
	if (nr_matched == 0)
	{
		FileName name;
		MDmics.getValue(EMDL_MICROGRAPH_NAME, name, 0);
		REPORT_ERROR("None of the cryoSPARC micrographs has the same name as a micrograph in " + fn_mics + ".\nExample from cryoSPARC: " + example + "\nExample from the STAR file: " + name);
	}
	if (nr_matched < mics.size())
		std::cout << " + WARNING: particles of the other micrographs, e.g. of " << example << ", will be left out" << std::endl;

	// The coordinates are fractions of the size of the micrograph. Do not use pixel sizes for this, as they may have
	// been calibrated differently in the two programs.
	std::cout << " + Reading the sizes of the micrographs..." << std::endl;
	long int nr_unreadable = 0, nr_different = 0;
	std::string fn_unreadable, fn_different;
	// (many threads: this only waits for the file system)
	#pragma omp parallel for num_threads(32) schedule(dynamic, 4)
	for (long int i = 0; i < (long int)mics.size(); i++)
	{
		Micrograph &mic = mics[i];
		if (mic.imic < 0) continue;
		long int xdim = 0, ydim = 0;
		try
		{
			Image<float> Iheader;
			int x, y, z;
			long int n;
			Iheader.read(mic.name, false);
			Iheader.getDimensions(x, y, z, n);
			xdim = x;
			ydim = y;
		}
		catch (RelionError &) {}

		#pragma omp critical(match_micrographs)
		{
			if (xdim <= 0)
			{
				nr_unreadable++;
				fn_unreadable = mic.name;
			}
			else if (fabs((double)xdim / mic.xdim - (double)ydim / mic.ydim) > 0.01 * xdim / mic.xdim)
			{
				nr_different++;
				fn_different = mic.name + " (" + integerToString(xdim) + " x " + integerToString(ydim) + ") and " + mic.cs_path + " (" + integerToString(mic.xdim) + " x " + integerToString(mic.ydim) + ")";
			}
			mic.xdim = xdim;
			mic.ydim = ydim;
		}
	}
	if (nr_unreadable > 0)
		REPORT_ERROR(integerToString(nr_unreadable) + " micrographs cannot be read, e.g. " + fn_unreadable);
	if (nr_different > 0)
		REPORT_ERROR(integerToString(nr_different) + " micrographs have another aspect ratio than in cryoSPARC, e.g. " + fn_different);
}

// Fourier transform at low resolution of a square image with the given size in pixels of the result. By default
// it keeps about 170 - 20 A, where particles in single micrographs are visible
static void getLowPassTransform(const MultidimArray<RFLOAT> &image, double angpix, int size, MultidimArray<Complex> &FT, double highres = 20., double lowres = 167.)
{
	MultidimArray<RFLOAT> copy = image;
	const RFLOAT avg = copy.computeAvg();
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(copy) DIRECT_MULTIDIM_ELEM(copy, n) -= avg;

	FourierTransformer transformer;
	MultidimArray<Complex> Fimg;
	transformer.FourierTransform(copy, Fimg, true);
	windowFourierTransform(Fimg, FT, size);

	const double box = angpix * XSIZE(image);
	double power = 0.;
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(FT)
	{
		const double r2 = (ip * ip + jp * jp) / (box * box);
		const double filter = exp(-r2 * highres * highres) * (1. - exp(-r2 * lowres * lowres));
		Complex &value = DIRECT_A2D_ELEM(FT, i, j);
		value *= filter;
		power += norm(value) * ((jp == 0) ? 1. : 2.);
	}
	const double scale = (power > 0.) ? 1. / sqrt(power) : 0.;
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(FT) DIRECT_MULTIDIM_ELEM(FT, n) *= scale;
}

// Highest correlation (of either contrast, with its sign) for shifts up to a quarter of the box
static double getCorrelation(const MultidimArray<Complex> &F1, const MultidimArray<Complex> &F2)
{
	MultidimArray<Complex> Fcc;
	Fcc.resize(F1);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fcc)
		DIRECT_MULTIDIM_ELEM(Fcc, n) = DIRECT_MULTIDIM_ELEM(F1, n) * conj(DIRECT_MULTIDIM_ELEM(F2, n));

	const int size = YSIZE(F1);
	MultidimArray<RFLOAT> Mcc;
	Mcc.resize(size, size);
	FourierTransformer transformer;
	transformer.inverseFourierTransform(Fcc, Mcc);

	double best = 0.;
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Mcc)
	{
		const int y = (i < size / 2) ? i : i - size, x = (j < size / 2) ? j : j - size;
		const double value = DIRECT_A2D_ELEM(Mcc, i, j);
		if (4 * abs(y) <= size && 4 * abs(x) <= size && fabs(value) > fabs(best)) best = value;
	}
	return best;
}

// Look for some of the particle images in the micrographs: are they at their coordinates, or at the coordinates
// mirrored in Y (and are mirrored themselves)? Returns false if that cannot be decided.
bool CryosparcImporter::checkOrientation(const std::vector<std::string> &stack_names, bool &is_flipped, double &cc_best, double &cc_other, double &cc_signed)
{
	const int max_mics = 12, max_parts_per_mic = 4;
	const Column xfrac = find("location/center_x_frac"), yfrac = find("location/center_y_frac");
	const Column blob_idx = find("blob/idx"), blob_psize = find("blob/psize_A"), blob_shape = find("blob/shape");
	const Column mic_psize = find("location/micrograph_psize_A"), shape = find("location/micrograph_shape");

	std::vector<std::vector<size_t> > mic_parts(mics.size());
	for (size_t i = 0; i < nr_parts; i++)
		if (mics[part_mic[i]].imic >= 0) mic_parts[part_mic[i]].push_back(i);

	// Spread over the data set: one micrograph from each of 48 parts, and first from every fourth part
	std::vector<int> order;
	const size_t nr_spread = 4 * max_mics;
	for (size_t first = 0; first < 4; first++)
		for (size_t part = first; part < nr_spread; part += 4)
			for (size_t m = part * mics.size() / nr_spread; m < (part + 1) * mics.size() / nr_spread; m++)
				if (mic_parts[m].size() > 0)
				{
					order.push_back(m);
					break;
				}

	double sum_direct = 0., sum_flipped = 0., sum_signed = 0.;
	int nr_direct = 0, nr_flipped = 0, nr_tested_mics = 0;
	for (size_t o = 0; o < order.size() && nr_tested_mics < max_mics; o++)
	{
		const int m = order[o];
		const Micrograph &mic = mics[m];
		Image<RFLOAT> Imic, Ipart;
		int nr_tested = 0;
		for (size_t p = 0; p < mic_parts[m].size() && nr_tested < max_parts_per_mic; p++)
		{
			const size_t i = mic_parts[m][p];
			const double angpix = blob_psize(i), box = angpix * blob_shape(i, 0);
			// Size in pixels of this box in the micrograph, in terms of the pixel size in cryoSPARC
			const double mic_angpix = ((mic_psize) ? mic_psize(i) : angpix) * shape(i, 1) / mic.xdim;
			const int size = 2 * ROUND(0.5 * box / mic_angpix);
			const long int x = ROUND(xfrac(i) * mic.xdim), y = ROUND(yfrac(i) * mic.ydim), y_flipped = mic.ydim - 1 - y;
			const long int x0 = x - size / 2, y0 = y - size / 2, y0_flipped = y_flipped - size / 2;
			if (size < 8 || x0 < 0 || x0 + size > mic.xdim || XMIPP_MIN(y0, y0_flipped) < 0 || XMIPP_MAX(y0, y0_flipped) + size > mic.ydim) continue;
			if (labs(y - y_flipped) < size / 2) continue; // both positions have the same particle

			if (nr_tested == 0) Imic.read(mic.name);
			FileName fn_img;
			fn_img.compose((long int)blob_idx(i) + 1, stack_names[i]);
			Ipart.read(fn_img);
			if (XSIZE(Ipart()) != YSIZE(Ipart())) REPORT_ERROR("Particle images are not square: " + fn_img);

			// Compare at about 5 A/pixel
			int small = 2 * ROUND(0.5 * box / 5.);
			small = XMIPP_MIN(small, XMIPP_MIN(size, (int)XSIZE(Ipart())));

			MultidimArray<RFLOAT> direct(size, size), flipped(size, size);
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(direct)
			{
				DIRECT_A2D_ELEM(direct, i, j) = DIRECT_A2D_ELEM(Imic(), y0 + i, x0 + j);
				// Row size/2 is the centre in both cases
				const long int row = XMIPP_MIN(y_flipped + size / 2 - i, mic.ydim - 1);
				DIRECT_A2D_ELEM(flipped, i, j) = DIRECT_A2D_ELEM(Imic(), row, x0 + j);
			}
			MultidimArray<Complex> Fpart, Fdirect, Fflipped;
			getLowPassTransform(Ipart(), angpix, small, Fpart);
			getLowPassTransform(direct, mic_angpix, small, Fdirect);
			getLowPassTransform(flipped, mic_angpix, small, Fflipped);
			const double cc_direct = getCorrelation(Fpart, Fdirect), cc_flipped = getCorrelation(Fpart, Fflipped);

			sum_direct += fabs(cc_direct);
			sum_flipped += fabs(cc_flipped);
			sum_signed += (fabs(cc_direct) > fabs(cc_flipped)) ? cc_direct : cc_flipped;
			if (fabs(cc_direct) > fabs(cc_flipped)) nr_direct++;
			else nr_flipped++;
			nr_tested++;
		}
		if (nr_tested > 0) nr_tested_mics++;
	}

	const int nr_all = nr_direct + nr_flipped;
	cc_best = cc_other = cc_signed = 0.;
	if (nr_all == 0) return false;
	is_flipped = (sum_flipped > sum_direct);
	cc_best = XMIPP_MAX(sum_direct, sum_flipped) / nr_all;
	cc_other = XMIPP_MIN(sum_direct, sum_flipped) / nr_all;
	cc_signed = sum_signed / nr_all;
	return nr_all >= 3 && XMIPP_MAX(nr_direct, nr_flipped) >= 0.8 * nr_all && cc_best > 1.3 * cc_other;
}

// Read a rectangle of a 2D MRC image (little-endian, modes 0, 1, 2, 6 and 12) without reading the rest of it.
// Returns false for other files, which have to be read as a whole.
static bool readMrcArea(const FileName &fn, long int x0, long int y0, long int width, long int height, MultidimArray<RFLOAT> &area)
{
	const std::string ext = fn.getExtension();
	if (ext != "mrc" && ext != "mrcs") return false;
	const int fd = open(fn.c_str(), O_RDONLY);
	if (fd < 0) return false;
	int32_t header[256];
	bool is_ok = (pread(fd, header, 1024, 0) == 1024);
	const long int nx = header[0], ny = header[1], mode = header[3], nsymbt = header[23];
	const unsigned char *stamp = (const unsigned char *)header + 212;
	const int bytes = (mode == 0) ? 1 : (mode == 1 || mode == 6 || mode == 12) ? 2 : (mode == 2) ? 4 : 0;
	is_ok = is_ok && stamp[0] == 68 && bytes > 0 && nsymbt >= 0 && x0 >= 0 && y0 >= 0 && x0 + width <= nx && y0 + height <= ny;
	if (is_ok)
	{
		// Only a few small pieces of the file are needed: no read-ahead
		posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
		std::vector<char> row(width * bytes);
		area.resize(height, width);
		for (long int i = 0; i < height && is_ok; i++)
		{
			const off_t offset = 1024 + nsymbt + ((off_t)(y0 + i) * nx + x0) * bytes;
			is_ok = (pread(fd, row.data(), row.size(), offset) == (ssize_t)row.size());
			for (long int j = 0; j < width && is_ok; j++)
			{
				const char *value = row.data() + j * bytes;
				RFLOAT &out = DIRECT_A2D_ELEM(area, i, j);
				if (mode == 0) out = *(const signed char *)value;
				else if (mode == 1) out = readAs<int16_t>(value);
				else if (mode == 6) out = readAs<uint16_t>(value);
				else if (mode == 12) out = half2float(readAs<float16>(value));
				else out = readAs<float>(value);
			}
		}
	}
	close(fd);
	return is_ok;
}

// Highest correlation (of either sign) in the cross-correlation map with the transform F (of size 'small'), for shifts up to a
// quarter of the box. The position of the peak is returned in pixels of a twice finer map, with sub-pixel precision.
static double findCorrelationPeak(MultidimArray<Complex> &F, int small, double &dx, double &dy)
{
	const int big = 2 * small;
	MultidimArray<Complex> Fbig;
	windowFourierTransform(F, Fbig, big);
	MultidimArray<RFLOAT> Mcc(big, big);
	FourierTransformer transformer;
	transformer.inverseFourierTransform(Fbig, Mcc);

	int best_i = 0, best_j = 0;
	double best = 0.;
	for (int i = 0; i < big; i++)
		for (int j = 0; j < big; j++)
		{
			const int y = (i < big / 2) ? i : i - big, x = (j < big / 2) ? j : j - big;
			const double value = DIRECT_A2D_ELEM(Mcc, i, j);
			if (4 * abs(y) <= big && 4 * abs(x) <= big && fabs(value) > fabs(best))
			{
				best = value;
				best_i = i;
				best_j = j;
			}
		}
	// Sub-pixel position from a parabola through the peak and its neighbours
	const double sign = (best < 0.) ? -1. : 1.;
	auto at = [&](int i, int j) { return sign * DIRECT_A2D_ELEM(Mcc, (i + big) % big, (j + big) % big); };
	auto vertex = [](double before, double peak, double after) {
		const double denominator = before - 2. * peak + after;
		return (denominator < 0.) ? XMIPP_MAX(-0.5, XMIPP_MIN(0.5, 0.5 * (before - after) / denominator)) : 0.;
	};
	dy = ((best_i < big / 2) ? best_i : best_i - big) + vertex(at(best_i - 1, best_j), at(best_i, best_j), at(best_i + 1, best_j));
	dx = ((best_j < big / 2) ? best_j : best_j - big) + vertex(at(best_i, best_j - 1), at(best_i, best_j), at(best_i, best_j + 1));
	return best;
}

// Motion correction in different programs can place the same micrograph several pixels apart, e.g. because
// they align the frames to different reference frames. Measure that shift for every micrograph, by looking up
// some of its particle images (mirrored if the Y axis is flipped) in the new micrograph. The shift is in pixels
// of the new micrograph and points from the position in cryoSPARC to that in the new micrograph. shift_cc is
// the average correlation of the particles at the shift, and -1 if the shift was not measured.
void CryosparcImporter::measureShifts(const std::vector<std::string> &stack_names, bool is_flipped, std::vector<double> &shift_x, std::vector<double> &shift_y, std::vector<double> &shift_cc)
{
	const int max_parts_per_mic = 8;
	const double max_disagreement = 3.; // in pixels of the micrograph
	const bool do_debug = (getenv("RELION_CS_IMPORT_DEBUG") != NULL);
	const Column xfrac = find("location/center_x_frac"), yfrac = find("location/center_y_frac");
	const Column blob_idx = find("blob/idx"), blob_psize = find("blob/psize_A"), blob_shape = find("blob/shape");
	const Column mic_psize = find("location/micrograph_psize_A"), shape = find("location/micrograph_shape");

	std::vector<std::vector<size_t> > mic_parts(mics.size());
	for (size_t ipart = 0; ipart < nr_parts; ipart++)
		if (mics[part_mic[ipart]].imic >= 0) mic_parts[part_mic[ipart]].push_back(ipart);
	std::vector<int> todo;
	for (size_t m = 0; m < mics.size(); m++)
		if (mic_parts[m].size() > 0) todo.push_back(m);

	shift_x.assign(mics.size(), 0.);
	shift_y.assign(mics.size(), 0.);
	shift_cc.assign(mics.size(), -1.);

	// Reading the micrographs takes most of the time, mostly waiting for the file system
	const int nr_threads = 48;
	std::cout << " + Measuring the shift of each micrograph relative to cryoSPARC's (" << todo.size() << " micrographs, " << nr_threads << " threads)..." << std::endl;
	long int nr_done = 0;
	const long int bar_step = XMIPP_MAX(1, (long int)todo.size() / 60);
	init_progress_bar(todo.size());

	#pragma omp parallel for num_threads(nr_threads) schedule(dynamic, 1)
	for (long int t = 0; t < (long int)todo.size(); t++)
	{
		const int m = todo[t];
		const Micrograph &mic = mics[m];
		const std::vector<size_t> &parts = mic_parts[m];
		Image<RFLOAT> Imic, Ipart;
		bool is_read = false;
		MultidimArray<Complex> Fsum, Fproduct;
		int nr_used = 0, small = 0, size_used = 0;
		std::vector<double> part_dx, part_dy;

		// Particles spread over the micrograph's list; skip those whose box does not fit in the micrograph
		const int nr_try = XMIPP_MIN((int)parts.size(), 3 * max_parts_per_mic);
		for (int k = 0; k < nr_try && nr_used < max_parts_per_mic; k++)
		{
			const size_t ipart = parts[(size_t)k * parts.size() / nr_try];
			const double angpix = blob_psize(ipart), box = angpix * blob_shape(ipart, 0);
			const double mic_angpix = ((mic_psize) ? mic_psize(ipart) : angpix) * shape(ipart, 1) / mic.xdim;
			const int size = 2 * ROUND(0.5 * box / mic_angpix);
			const long int x = ROUND(xfrac(ipart) * mic.xdim), y0_cs = ROUND(yfrac(ipart) * mic.ydim);
			const long int y = (is_flipped) ? mic.ydim - 1 - y0_cs : y0_cs;
			const long int x0 = x - size / 2, y0 = y - size / 2;
			if (size < 8 || x0 < 0 || y0 < 0 || x0 + size > mic.xdim || y0 + size > mic.ydim) continue;

			// Compare at about 2 A per pixel
			int my_small = 2 * ROUND(0.5 * box / 2.);
			my_small = XMIPP_MIN(my_small, XMIPP_MIN(size, (int)blob_shape(ipart, 0)));
			if (nr_used > 0 && (my_small != small || size != size_used)) continue;

			FileName fn_img;
			fn_img.compose((long int)blob_idx(ipart) + 1, stack_names[ipart]);
			Ipart.read(fn_img);
			const int npix = XSIZE(Ipart());
			if (npix != YSIZE(Ipart()) || npix < 8) continue;

			// The particle image, mirrored about its centre (row npix/2) if the Y axis is flipped, and the same area in the micrograph
			MultidimArray<RFLOAT> part(npix, npix), area;
			for (long int i = 0; i < npix; i++)
				for (long int j = 0; j < npix; j++)
					DIRECT_A2D_ELEM(part, i, j) = DIRECT_A2D_ELEM(Ipart(), (is_flipped) ? (npix - i) % npix : i, j);
			// Only this area of MRC files is read
			if (is_read || !readMrcArea(mic.name, x0, y0, size, size, area))
			{
				if (!is_read)
				{
					Imic.read(mic.name);
					is_read = true;
				}
				if (XSIZE(Imic()) != mic.xdim || YSIZE(Imic()) != mic.ydim) break;
				area.resize(size, size);
				for (long int i = 0; i < size; i++)
					for (long int j = 0; j < size; j++)
						DIRECT_A2D_ELEM(area, i, j) = DIRECT_A2D_ELEM(Imic(), y0 + i, x0 + j);
			}

			// Down to about 8 A, which particles in single micrographs show well (and the stack images share the noise of the micrographs)
			MultidimArray<Complex> Fpart, Farea;
			getLowPassTransform(part, angpix, my_small, Fpart, 8., 150.);
			getLowPassTransform(area, mic_angpix, my_small, Farea, 8., 150.);
			if (nr_used == 0)
			{
				Fsum.initZeros(Farea);
				small = my_small;
				size_used = size;
			}
			Fproduct.resize(Farea);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fproduct)
				DIRECT_MULTIDIM_ELEM(Fproduct, n) = DIRECT_MULTIDIM_ELEM(Farea, n) * conj(DIRECT_MULTIDIM_ELEM(Fpart, n));
			Fsum += Fproduct;
			// Where would this particle alone put it?
			double dx, dy;
			findCorrelationPeak(Fproduct, small, dx, dy);
			part_dx.push_back(dx);
			part_dy.push_back(dy);
			nr_used++;
		}

		if (nr_used > 0)
		{
			// The correlations of all particles together. With normalised transforms, each particle contributes its correlation coefficient
			double dx, dy;
			const double cc = fabs(findCorrelationPeak(Fsum, small, dx, dy)) / nr_used;
			// From pixels of the correlation map to those of the micrograph
			const double scale = (double)size_used / (2 * small);
			// Trust it only if at least two particles alone are found there too (or a single one, very clearly)
			int nr_agree = 0;
			for (int k = 0; k < nr_used; k++)
				if (scale * XMIPP_MAX(fabs(part_dx[k] - dx), fabs(part_dy[k] - dy)) <= max_disagreement) nr_agree++;
			const bool is_ok = (nr_used == 1) ? (cc >= 0.4) : (nr_agree >= 2 && cc >= 0.15);
			if (is_ok)
			{
				shift_x[m] = dx * scale;
				shift_y[m] = dy * scale;
				shift_cc[m] = cc;
			}
			if (do_debug)
			{
				#pragma omp critical(import_shift_debug)
				std::cerr << "SHIFT " << mic.name << " " << dx * scale << " " << dy * scale << " cc " << cc << " particles " << nr_used << " agree " << nr_agree << ((is_ok) ? " ok" : " REJECTED") << std::endl;
			}
		}

		#pragma omp critical(import_shift_progress)
		{
			nr_done++;
			if (nr_done % bar_step == 0) progress_bar(nr_done);
		}
	}
	progress_bar(todo.size());
}

// --------------------------------------------------------------- conversion

void CryosparcImporter::run()
{
	if (fn_odir == "") fn_odir = "./";
	if (fn_odir[fn_odir.length()-1] != '/') fn_odir += "/";
	if (!exists(fn_odir)) mktree(fn_odir);
	if (optics_group_name != "" && !optics_group_name.validateCharactersStrict())
		REPORT_ERROR("The optics group name may contain only numbers, alphabets and hyphen(-).");

	readInput();
	findProjectDirectory();

	// ---- Particle images
	const Column blob_path = find("blob/path"), blob_idx = find("blob/idx"), blob_shape = find("blob/shape"), blob_psize = find("blob/psize_A"), blob_sign = find("blob/sign");
	if (!blob_idx || !blob_shape || !blob_psize) REPORT_ERROR("The .cs file(s) do not describe the particle images (blob/idx, blob/shape and blob/psize_A).");

	std::map<std::string, bool> links;
	std::vector<std::string> stacks;
	std::vector<int> part_stack(nr_parts);
	{
		std::unordered_map<std::string, int> stack_of_path;
		for (size_t i = 0; i < nr_parts; i++)
		{
			const std::string cs_path = blob_path.str(i);
			auto it = stack_of_path.find(cs_path);
			if (it == stack_of_path.end())
			{
				std::string name = getImagePath(cs_path, links);
				// RELION would read .mrc files as volumes
				if (name.size() > 4 && name.compare(name.size() - 4, 4, ".mrc") == 0) name += ":mrcs";
				it = stack_of_path.insert(std::make_pair(cs_path, (int)stacks.size())).first;
				stacks.push_back(name);
			}
			part_stack[i] = it->second;
		}
	}
	long int nr_absent = 0;
	std::string fn_absent;
	#pragma omp parallel for num_threads(32) schedule(dynamic, 16)
	for (long int i = 0; i < (long int)stacks.size(); i++)
	{
		if (access(FileName(stacks[i]).removeFileFormat().c_str(), R_OK) != 0)
		{
			#pragma omp critical(import_absent)
			{
				nr_absent++;
				fn_absent = stacks[i];
			}
		}
	}
	if (nr_absent > 0)
		REPORT_ERROR(integerToString(nr_absent) + " of the " + integerToString(stacks.size()) + " files with particle images cannot be read, e.g. " + fn_absent);

	// ---- Micrographs
	readMicrographNames(links);
	const bool has_mics = (mics.size() > 0);
	const Column xfrac = find("location/center_x_frac"), yfrac = find("location/center_y_frac");

	ObservationModel obsModelMic;
	MetaDataTable MDmics;
	bool is_flipped = false;
	std::vector<double> mic_shift_x, mic_shift_y, mic_shift_cc;
	const double min_shift_cc = 0.15; // lower correlations are not trusted (see measureShifts)
	if (fn_mics != "")
	{
		if (!has_mics || !xfrac || !yfrac)
			REPORT_ERROR("The .cs file(s) have no micrograph names and particle coordinates (location/...), so the particles cannot be assigned to " + fn_mics + ". Are you missing a passthrough file?");
		ObservationModel::loadSafely(fn_mics, obsModelMic, MDmics, "micrographs", 1);
		if (!MDmics.containsLabel(EMDL_MICROGRAPH_NAME) || MDmics.numberOfObjects() == 0)
			REPORT_ERROR("There are no micrographs (rlnMicrographName) in " + fn_mics);
		matchMicrographs(MDmics);

		std::vector<std::string> stack_names(nr_parts);
		for (size_t i = 0; i < nr_parts; i++) stack_names[i] = stacks[part_stack[i]];
		double cc_best, cc_other, cc_signed;
		bool found_flipped;
		const bool is_found = checkOrientation(stack_names, found_flipped, cc_best, cc_other, cc_signed);
		char text[200];
		snprintf(text, 200, "correlation %.2f, versus %.2f for the opposite orientation", cc_best, cc_other);
		if (is_found)
		{
			std::cout << " + Looked up some particle images in the new micrographs: their Y axis is " << ((found_flipped) ? "MIRRORED relative to" : "the same as in") << " cryoSPARC (" << text << ")" << std::endl;
			if (cc_signed > 0.)
				std::cout << " + WARNING: these particle images have the same contrast as the micrographs, whereas RELION needs inverted contrast (white particles)" << std::endl;
			if ((flip_mode == FLIP_YES && !found_flipped) || (flip_mode == FLIP_NO && found_flipped))
				std::cout << " + WARNING: this contradicts your choice for flipping Y. Your choice will be used, but the coordinates are probably wrong!" << std::endl;
		}
		else
		{
			std::cout << " + WARNING: could not recognise the particle images in the new micrographs at either orientation of the Y axis (" << text << ")" << std::endl;
			if (flip_mode == FLIP_AUTO)
				REPORT_ERROR("Cannot decide whether to flip the Y axis. Are these really the same micrographs? If so, choose yes or no for flipping Y (--cs_flip_y).");
		}
		is_flipped = (flip_mode == FLIP_AUTO) ? found_flipped : (flip_mode == FLIP_YES);

		if (do_measure_shifts)
		{
			measureShifts(stack_names, is_flipped, mic_shift_x, mic_shift_y, mic_shift_cc);
			std::vector<double> sx, sy, cc;
			long int nr_failed = 0;
			for (size_t m = 0; m < mics.size(); m++)
			{
				if (mic_shift_cc[m] >= min_shift_cc)
				{
					sx.push_back(mic_shift_x[m]);
					sy.push_back(mic_shift_y[m]);
					cc.push_back(mic_shift_cc[m]);
				}
				else if (mics[m].imic >= 0)
				{
					nr_failed++;
					mic_shift_cc[m] = -1.;
				}
			}
			if (sx.size() > 0)
			{
				auto stats = [](const std::vector<double> &v, double &avg, double &sd, double &largest) {
					avg = sd = largest = 0.;
					for (double x : v) { avg += x; largest = XMIPP_MAX(largest, fabs(x)); }
					avg /= v.size();
					for (double x : v) sd += (x - avg) * (x - avg);
					sd = sqrt(sd / v.size());
				};
				double ax, sdx, lx, ay, sdy, ly, acc, sdcc, lcc;
				stats(sx, ax, sdx, lx);
				stats(sy, ay, sdy, ly);
				stats(cc, acc, sdcc, lcc);
				char text[400];
				snprintf(text, 400, "average (%.1f, %.1f), standard deviation (%.1f, %.1f), largest (%.1f, %.1f); average correlation of the particles %.2f",
				         ax, ay, sdx, sdy, lx, ly, acc);
				std::cout << " + Shifts in X and Y (in pixels of the new micrographs) of the particles relative to cryoSPARC's micrographs:\n   " << text << std::endl;
				std::cout << " + The coordinates include these shifts" << std::endl;
			}
			if (nr_failed > 0)
				std::cout << " + WARNING: could not find the particles in " << nr_failed << " micrographs: their coordinates are not shifted" << std::endl;
		}
		else
			std::cout << " + The shifts of the micrographs relative to cryoSPARC's are not measured: the coordinates can be off by several pixels" << std::endl;
	}
	else
	{
		is_flipped = (flip_mode == FLIP_YES);
		if (has_mics && flip_mode == FLIP_AUTO)
			std::cout << " + The particles keep their cryoSPARC micrographs and coordinates (no flip in Y is needed for those)" << std::endl;
	}
	if (!has_mics)
		std::cout << " + WARNING: no micrographs in the .cs file(s): using the names of the particle stacks as rlnMicrographName, without coordinates" << std::endl;

	// ---- Alignments: those of the main file if it has any. Otherwise (e.g. after reference-based motion
	// correction or extraction) those in the passthrough files
	std::string align, align_kind;
	size_t ifile_align = 0;
	for (int attempt = 0; attempt < 3 && align == ""; attempt++)
	{
		for (size_t ifile = (attempt == 0) ? 0 : 1; ifile < ((attempt == 0) ? 1 : files.size()) && align == ""; ifile++)
		{
			ifile_align = ifile;
			if (attempt != 2 && files[ifile].has("alignments3D/pose")) { align = "alignments3D"; align_kind = "3D"; }
			else if (attempt != 2 && files[ifile].has("alignments3D_multi/pose")) { align = "alignments3D_multi"; align_kind = "multi"; }
			else if (attempt != 2 && files[ifile].has("alignments_class_0/pose")) { align = "alignments_class_"; align_kind = "separate"; }
			else if (attempt != 1 && files[ifile].has("alignments2D/pose")) { align = "alignments2D"; align_kind = "2D"; }
		}
	}
	Column pose, shift, align_psize, posterior, aligned_class, split;
	std::vector<Column> class_pose, class_shift, class_posterior;
	int nr_classes = 1;
	if (align != "")
	{
		const std::string first = (align_kind == "separate") ? align + "0" : align;
		pose = findIn(ifile_align, first + "/pose");
		shift = findIn(ifile_align, first + "/shift");
		align_psize = findIn(ifile_align, first + "/psize_A");
		posterior = findIn(ifile_align, first + "/class_posterior");
		aligned_class = findIn(ifile_align, first + "/class");
		split = findIn(ifile_align, first + "/split");
		if (!shift) REPORT_ERROR("There are poses, but no shifts in " + files[ifile_align].fn);
		if (align_kind == "multi")
		{
			nr_classes = pose.field->shape[0];
			if (!posterior || !aligned_class) REPORT_ERROR("Incomplete alignments for multiple classes in " + files[ifile_align].fn);
		}
		if (align_kind == "separate")
		{
			for (nr_classes = 0; files[ifile_align].has(align + integerToString(nr_classes) + "/pose"); nr_classes++)
			{
				const std::string name = align + integerToString(nr_classes);
				class_pose.push_back(findIn(ifile_align, name + "/pose"));
				class_shift.push_back(findIn(ifile_align, name + "/shift"));
				class_posterior.push_back(findIn(ifile_align, name + "/class_posterior"));
				if (!class_shift.back() || !class_posterior.back()) REPORT_ERROR("Incomplete alignments for multiple classes in " + files[ifile_align].fn);
			}
		}
		std::cout << " + Orientations and offsets: from " << ((align_kind == "2D") ? "the 2D alignment" : (align_kind == "3D") ? "the 3D alignment" : "the most probable of " + integerToString(nr_classes) + " classes")
		          << " in " << files[ifile_align].fn << std::endl;
	}
	else
		std::cout << " + The particles have no orientations and offsets" << std::endl;

	bool has_halves = false;
	for (size_t i = 1; i < nr_parts && split && !has_halves; i++) has_halves = (split(i) != split(0));
	if (has_halves && align_kind != "2D") std::cout << " + The particles keep their half-sets (rlnRandomSubset)" << std::endl;
	else has_halves = false;

	// ---- CTF parameters
	const Column ctf_kv = find("ctf/accel_kv"), ctf_cs = find("ctf/cs_mm"), ctf_ac = find("ctf/amp_contrast"), ctf_group = find("ctf/exp_group_id");
	const Column df1 = find("ctf/df1_A"), df2 = find("ctf/df2_A"), df_angle = find("ctf/df_angle_rad"), phase_shift = find("ctf/phase_shift_rad");
	const Column tilt = find("ctf/tilt_A"), trefoil = find("ctf/trefoil_A"), tetra = find("ctf/tetra_A"), anisomag = find("ctf/anisomag");
	if (!ctf_kv || !ctf_cs || !ctf_ac || !df1 || !df2 || !df_angle)
		REPORT_ERROR("There are no CTF parameters (ctf/...) in the .cs file(s). Are you missing a passthrough file?");
	const Column mic_psize = find("location/micrograph_psize_A"), ncc = find("pick_stats/ncc_score");
	const Column tube = find("filament/filament_uid"), tube_pose = find("filament/filament_pose");

	// ---- Particles and their optics groups: one for each set of optical parameters, exposure group in cryoSPARC
	// and optics group in the micrographs STAR file
	MetaDataTable MDpart, MDopt;
	MDpart.setName("particles");
	MDopt.setName("optics");

	enum { MIC_GROUP, EXP_GROUP, KV, CS, AC, PSIZE, BOX, MIC_PSIZE, TILT_X, TILT_Y, TREFOIL_X, TREFOIL_Y, TETRA, ANISOMAG = TETRA + 4, NR_KEYS = ANISOMAG + 4 };
	std::map<std::vector<double>, int> groups;
	std::vector<std::vector<double> > group_keys;
	std::vector<long int> group_sizes;
	std::vector<double> key(NR_KEYS), last_key;
	int last_group = -1;
	std::unordered_map<unsigned long long, int> tube_of_uid;
	std::vector<int> mic_nr_tubes(XMIPP_MAX(mics.size(), (size_t)1), 0);
	long int nr_left_out = 0, nr_same_contrast = 0;
	Matrix2D<RFLOAT> A(3, 3);
	// Sub-pixel parts of the micrograph shifts (in A), for each particle in MDpart
	std::vector<double> shift_rest_x, shift_rest_y;
	// Pixel size of the new micrographs, as re-extraction will use it
	std::vector<double> mic_group_angpix;
	if (fn_mics != "")
		for (long int g = 0; g < obsModelMic.opticsMdt.numberOfObjects(); g++)
		{
			RFLOAT val = 0.;
			obsModelMic.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, val, g);
			mic_group_angpix.push_back(val);
		}

	for (size_t i = 0; i < nr_parts; i++)
	{
		const Micrograph *mic = (has_mics) ? &mics[part_mic[i]] : NULL;
		if (fn_mics != "" && mic->imic < 0)
		{
			nr_left_out++;
			continue;
		}
		if (blob_sign && blob_sign(i) > 0.) nr_same_contrast++;
		if (blob_shape(i, 0) != blob_shape(i, 1)) REPORT_ERROR("The particle images are not square.");

		const double angpix = blob_psize(i);
		key[MIC_GROUP] = (fn_mics != "") ? mic->group : -1;
		key[EXP_GROUP] = (ctf_group) ? ctf_group(i) : 0.;
		key[KV] = ctf_kv(i);
		key[CS] = ctf_cs(i);
		key[AC] = ctf_ac(i);
		key[PSIZE] = angpix;
		key[BOX] = blob_shape(i, 0);
		key[MIC_PSIZE] = (mic_psize) ? mic_psize(i) : -1.;
		for (int j = 0; j < 2; j++) key[TILT_X + j] = (tilt) ? tilt(i, j) : 0.;
		for (int j = 0; j < 2; j++) key[TREFOIL_X + j] = (trefoil) ? trefoil(i, j) : 0.;
		for (int j = 0; j < 4; j++) key[TETRA + j] = (tetra) ? tetra(i, j) : 0.;
		for (int j = 0; j < 4; j++) key[ANISOMAG + j] = (anisomag) ? anisomag(i, j) : 0.;
		if (last_group < 0 || key != last_key)
		{
			auto it = groups.find(key);
			if (it == groups.end())
			{
				it = groups.insert(std::make_pair(key, (int)group_keys.size())).first;
				group_keys.push_back(key);
				group_sizes.push_back(0);
			}
			last_group = it->second;
			last_key = key;
		}
		group_sizes[last_group]++;

		MDpart.addObject();
		FileName fn_img;
		fn_img.compose((long int)blob_idx(i) + 1, stacks[part_stack[i]]);
		MDpart.setValue(EMDL_IMAGE_NAME, fn_img);
		if (has_mics)
		{
			MDpart.setValue(EMDL_MICROGRAPH_NAME, mic->name);
			if (xfrac && yfrac)
			{
				// cryoSPARC's images are centred on the rounded position. RELION's extraction truncates the
				// coordinates, so these stay integers: the rest of the shift can go into the offsets
				long int x = ROUND(xfrac(i) * mic->xdim), y = ROUND(yfrac(i) * mic->ydim);
				if (is_flipped) y = mic->ydim - 1 - y;
				double rest_x = 0., rest_y = 0.;
				if (mic_shift_cc.size() > 0 && mic_shift_cc[part_mic[i]] >= 0.)
				{
					const double sx = mic_shift_x[part_mic[i]], sy = mic_shift_y[part_mic[i]];
					x += ROUND(sx);
					y += ROUND(sy);
					rest_x = (sx - ROUND(sx)) * mic_group_angpix[mic->group];
					rest_y = (sy - ROUND(sy)) * mic_group_angpix[mic->group];
				}
				MDpart.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)x);
				MDpart.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)y);
				shift_rest_x.push_back(rest_x);
				shift_rest_y.push_back(rest_y);
			}
		}
		else
			MDpart.setValue(EMDL_MICROGRAPH_NAME, (FileName)FileName(stacks[part_stack[i]]).removeFileFormat());

		MDpart.setValue(EMDL_IMAGE_OPTICS_GROUP, last_group + 1);

		MDpart.setValue(EMDL_CTF_DEFOCUSU, (RFLOAT)df1(i));
		MDpart.setValue(EMDL_CTF_DEFOCUSV, (RFLOAT)df2(i));
		MDpart.setValue(EMDL_CTF_DEFOCUS_ANGLE, (RFLOAT)RAD2DEG(df_angle(i)));
		MDpart.setValue(EMDL_CTF_PHASESHIFT, (RFLOAT)((phase_shift) ? RAD2DEG(phase_shift(i)) : 0.));

		if (align != "")
		{
			int c = 0;
			if (align_kind == "multi")
			{
				for (int k = 1; k < nr_classes; k++)
					if (posterior(i, k) > posterior(i, c)) c = k;
			}
			else if (align_kind == "separate")
			{
				for (int k = 1; k < nr_classes; k++)
					if (class_posterior[k](i) > class_posterior[c](i)) c = k;
			}
			const Column &my_pose = (align_kind == "separate") ? class_pose[c] : pose;
			const Column &my_shift = (align_kind == "separate") ? class_shift[c] : shift;
			const int element = (align_kind == "multi") ? c : 0;

			RFLOAT rot = 0., tilt_angle = 0., psi = 0.;
			if (align_kind == "2D")
				psi = RAD2DEG(my_pose(i));
			else
			{
				// The rotation as axis and angle (the length of the vector)
				const double v[3] = {my_pose(i, 3 * element), my_pose(i, 3 * element + 1), my_pose(i, 3 * element + 2)};
				const double angle = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
				const double s = (angle > 1e-12) ? sin(angle) / angle : 1.;
				const double t = (angle > 1e-12) ? (1. - cos(angle)) / (angle * angle) : 0.5;
				for (int row = 0; row < 3; row++)
					for (int col = 0; col < 3; col++)
						MAT_ELEM(A, row, col) = t * v[row] * v[col] + ((row == col) ? cos(angle) : 0.);
				MAT_ELEM(A, 0, 1) += s * v[2];
				MAT_ELEM(A, 0, 2) -= s * v[1];
				MAT_ELEM(A, 1, 0) -= s * v[2];
				MAT_ELEM(A, 1, 2) += s * v[0];
				MAT_ELEM(A, 2, 0) += s * v[1];
				MAT_ELEM(A, 2, 1) -= s * v[0];
				Euler_matrix2angles(A, rot, tilt_angle, psi);
			}
			MDpart.setValue(EMDL_ORIENT_ROT, rot);
			MDpart.setValue(EMDL_ORIENT_TILT, tilt_angle);
			MDpart.setValue(EMDL_ORIENT_PSI, psi);

			// Offsets are in pixels of the (possibly downsampled) images that were used in the alignment
			const double shift_angpix = (align_psize) ? align_psize(i) : angpix;
			MDpart.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, (RFLOAT)(shift_angpix * my_shift(i, 2 * element)));
			MDpart.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, (RFLOAT)(shift_angpix * my_shift(i, 2 * element + 1)));

			if (align_kind == "separate") MDpart.setValue(EMDL_PARTICLE_CLASS, c + 1);
			else if (aligned_class) MDpart.setValue(EMDL_PARTICLE_CLASS, (int)aligned_class(i, element) + 1);
			if (has_halves) MDpart.setValue(EMDL_PARTICLE_RANDOM_SUBSET, (int)split(i) + 1);
		}

		if (ncc) MDpart.setValue(EMDL_PARTICLE_AUTOPICK_FOM, (RFLOAT)ncc(i));

		if (tube && tube_pose)
		{
			// Filaments are numbered per micrograph in RELION
			auto it = tube_of_uid.find(tube.id(i));
			if (it == tube_of_uid.end())
				it = tube_of_uid.insert(std::make_pair(tube.id(i), ++mic_nr_tubes[(has_mics) ? part_mic[i] : 0])).first;
			MDpart.setValue(EMDL_PARTICLE_HELICAL_TUBE_ID, it->second);
			MDpart.setValue(EMDL_ORIENT_TILT_PRIOR, (RFLOAT)90.);
			MDpart.setValue(EMDL_ORIENT_PSI_PRIOR, (RFLOAT)(90. - RAD2DEG(tube_pose(i))));
			MDpart.setValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO, (RFLOAT)0.5);
		}
	}
	if (MDpart.numberOfObjects() == 0) REPORT_ERROR("No particles are left.");
	if (nr_left_out > 0)
		std::cout << " + WARNING: left out " << nr_left_out << " particles (" << percentage(nr_left_out, nr_parts) << "), because their micrographs are not in " << fn_mics << std::endl;
	if (nr_same_contrast > 0)
		std::cout << " + WARNING: according to cryoSPARC, " << nr_same_contrast << " particle images are dark on a light background. RELION needs white particles: invert them, e.g. with relion_preprocess --operate_on <STAR file> --invert_contrast" << std::endl;
	if (tube && tube_pose)
		std::cout << " + WARNING: the conversion of filament parameters has not been tested on real data. Please check them." << std::endl;

	// ---- Optics groups
	std::string group_base = optics_group_name;
	if (group_base == "")
	{
		// The name of the cryoSPARC job
		group_base = "cryosparc";
		const std::string dir = baseOf(directoryOf(realpath(fn_cs)));
		if (dir.size() > 0 && dir.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-") == std::string::npos) group_base += "-" + dir;
	}
	// Which aberrations does cryoSPARC have for these particles?
	bool has_tilt = false, has_trefoil = false, has_tetra = false, has_anisomag = false, has_zero_cs = false;
	double max_tetra = 0., max_anisomag = 0.;
	for (const std::vector<double> &k : group_keys)
	{
		for (int j = 0; j < 2; j++) has_tilt |= (k[TILT_X + j] != 0.);
		for (int j = 0; j < 2; j++) has_trefoil |= (k[TREFOIL_X + j] != 0.);
		for (int j = 0; j < 4; j++) max_tetra = XMIPP_MAX(max_tetra, fabs(k[TETRA + j]));
		for (int j = 0; j < 4; j++) max_anisomag = XMIPP_MAX(max_anisomag, fabs(k[ANISOMAG + j]));
		has_zero_cs |= (k[CS] <= 0.);
	}
	has_tetra = (max_tetra > 0.);
	has_anisomag = (max_anisomag > 0.);
	if (has_tilt && has_zero_cs) REPORT_ERROR("cryoSPARC has a beam tilt for these particles, but RELION cannot describe it with a spherical aberration of 0.");

	std::map<int, int> mic_group_count;
	for (const std::vector<double> &k : group_keys) mic_group_count[(int)k[MIC_GROUP]]++;
	std::set<std::string> names;
	for (size_t g = 0; g < group_keys.size(); g++)
	{
		const std::vector<double> &k = group_keys[g];
		MDopt.addObject();

		// Use the name of the micrographs' optics group if possible: re-extraction finds the group by its name
		std::string name = group_base;
		const int mic_group = (int)k[MIC_GROUP];
		if (mic_group >= 0 && optics_group_name == "")
			obsModelMic.opticsMdt.getValue(EMDL_IMAGE_OPTICS_GROUP_NAME, name, mic_group);
		if (mic_group_count[mic_group] > 1 || (optics_group_name != "" && group_keys.size() > 1)) name += "-eg" + integerToString((int)k[EXP_GROUP]);
		const std::string root = name;
		for (int copy = 2; !names.insert(name).second; copy++) name = root + "-" + integerToString(copy);
		MDopt.setValue(EMDL_IMAGE_OPTICS_GROUP_NAME, name);
		MDopt.setValue(EMDL_IMAGE_OPTICS_GROUP, (int)g + 1);

		double mic_angpix = k[MIC_PSIZE];
		if (mic_group >= 0)
		{
			RFLOAT val;
			std::string fn_mtf;
			if (obsModelMic.opticsMdt.getValue(EMDL_IMAGE_MTF_FILENAME, fn_mtf, mic_group)) MDopt.setValue(EMDL_IMAGE_MTF_FILENAME, fn_mtf);
			if (obsModelMic.opticsMdt.getValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, val, mic_group)) MDopt.setValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, val);
			if (obsModelMic.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, val, mic_group))
			{
				MDopt.setValue(EMDL_MICROGRAPH_PIXEL_SIZE, val);
				if (mic_angpix > 0. && fabs(val / mic_angpix - 1.) > 0.0005)
					std::cout << " + WARNING: the pixel size of the micrographs is " << mic_angpix << " A in cryoSPARC, but " << val << " A in " << fn_mics << " (optics group " << name
					          << "). The imported images keep the pixel size from cryoSPARC, but re-extracted particles will have the other one." << std::endl;
			}
		}
		else if (mic_angpix > 0.)
			MDopt.setValue(EMDL_MICROGRAPH_PIXEL_SIZE, (RFLOAT)mic_angpix);

		MDopt.setValue(EMDL_CTF_VOLTAGE, (RFLOAT)k[KV]);
		MDopt.setValue(EMDL_CTF_CS, (RFLOAT)k[CS]);
		MDopt.setValue(EMDL_CTF_Q0, (RFLOAT)k[AC]);
		MDopt.setValue(EMDL_IMAGE_PIXEL_SIZE, (RFLOAT)k[PSIZE]);
		MDopt.setValue(EMDL_IMAGE_SIZE, (int)k[BOX]);
		MDopt.setValue(EMDL_IMAGE_DIMENSIONALITY, 2);
		MDopt.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PREMULTIPLIED, false);

		// Odd aberrations. cryoSPARC's beam tilt (tilt_A) adds the phase 2 pi lambda^2 |k|^2 (tilt_A . k), and its trefoil
		// 2 pi lambda^2 / 3 |k|^3 (trefoil_x cos(3 phi) + trefoil_y sin(3 phi)), with k in 1/A. These signs and factors
		// were found by fitting the aberrations with RELION's CTF refinement for imported particles without them.
		if (has_tilt)
		{
			MDopt.setValue(EMDL_IMAGE_BEAMTILT_X, (RFLOAT)(-k[TILT_X] / (k[CS] * 1e7) * 1e3));
			MDopt.setValue(EMDL_IMAGE_BEAMTILT_Y, (RFLOAT)(-k[TILT_Y] / (k[CS] * 1e7) * 1e3));
		}
		if (has_trefoil)
		{
			const double voltage = k[KV] * 1e3, lambda = 12.2643247 / sqrt(voltage * (1. + voltage * 0.978466e-6));
			const double factor = 2. * PI * lambda * lambda / 3.;
			std::vector<double> odd(6, 0.); // Z(-1,1), Z(1,1), Z(-3,3), Z(-1,3), Z(1,3), Z(3,3)
			odd[5] = factor * k[TREFOIL_X];
			odd[2] = factor * k[TREFOIL_Y];
			MDopt.setValue(EMDL_IMAGE_ODD_ZERNIKE_COEFFS, odd);
		}
	}
	if (has_tilt || has_trefoil)
		std::cout << " + The " << ((has_tilt) ? "beam tilt" : "") << ((has_tilt && has_trefoil) ? " and " : "") << ((has_trefoil) ? "trefoil" : "")
		          << " from cryoSPARC are in rlnBeamTiltX/Y and rlnOddZernike of the optics groups" << std::endl;
	if (has_tetra || has_anisomag)
	{
		char text[300];
		snprintf(text, 300, "%s%s%s", (has_tetra) ? "tetrafoil (tetra_A, up to " : "", (has_tetra) ? (floatToString(max_tetra, 6, 0) + " A)").c_str() : "",
		         (has_anisomag) ? (std::string((has_tetra) ? " and " : "") + "anisotropic magnification (anisomag, up to " + floatToString(max_anisomag, 6, 4) + ")").c_str() : "");
		std::cout << " + WARNING: cryoSPARC's " << text << ((has_tetra && has_anisomag) ? " are" : " is") << " not transferred, because RELION's CTF refinement could not confirm the conventions.\n"
		          << "   If they matter at your resolution, fit them with RELION's CTF refinement (anisotropic magnification, 4th-order aberrations)." << std::endl;
	}

	if (is_flipped && has_mics)
		std::cout << " + Flipped the Y axis of the coordinates (rlnCoordinateY)" << std::endl;
	if (fn_mics != "" && do_reextract)
	{
		if (is_flipped) flipAlignmentsY(MDpart, MDopt, align_kind != "2D");
		bool has_rest = false;
		if (align != "" && shift_rest_x.size() == MDpart.numberOfObjects())
			for (long int i = 0; i < MDpart.numberOfObjects(); i++)
			{
				if (shift_rest_x[i] == 0. && shift_rest_y[i] == 0.) continue;
				// The particle is this much off the centre of the re-extracted image
				RFLOAT val;
				MDpart.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, val, i);
				MDpart.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, val - (RFLOAT)shift_rest_x[i], i);
				MDpart.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, val, i);
				MDpart.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, val - (RFLOAT)shift_rest_y[i], i);
				has_rest = true;
			}
		if (is_flipped || has_rest)
			std::cout << " + The " << ((is_flipped) ? "orientations, offsets and CTF parameters were flipped in Y, and the " : "") << ((has_rest) ? "offsets include the sub-pixel parts of the shifts of the micrographs" : "")
			          << ": they now describe particles that are re-extracted from the new micrographs, and no longer the cryoSPARC images in this STAR file" << std::endl;
	}
	else if (is_flipped && has_mics && align != "")
		std::cout << " + The orientations, offsets and CTF parameters still describe the cryoSPARC images. If you re-extract these particles,\n"
		          << "   do not re-centre them or continue from these orientations, or import again with --cs_for_reextraction" << std::endl;

	ObservationModel obsModel(MDopt);
	obsModel.save(MDpart, fn_odir + fn_out, "particles");
	std::cout << " + Written " << MDpart.numberOfObjects() << " particles in " << MDopt.numberOfObjects() << " optics group" << ((MDopt.numberOfObjects() > 1) ? "s" : "") << " to " << fn_odir + fn_out << std::endl;
}
