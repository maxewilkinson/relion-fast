/***************************************************************************
 *
 * Fast decoding of TIFF LZW strips (used by readTIFF in rwTIFF.h)
 *
 * libtiff 4.0.x (RHEL 8) decodes LZW at about 330 MB/s per core: 2.9 s for a K3 movie of 40 frames. This decoder
 * produces the same bytes about 7 times faster: dictionary entries point at earlier output (every new string is a
 * string already written plus one byte), so a code is a copy from the output instead of a walk down a prefix chain.
 *
 ***************************************************************************/
#ifndef TIFF_LZW_FAST_H_
#define TIFF_LZW_FAST_H_

#include <cstdint>
#include <cstring>
#include <cstddef>

static inline uint64_t tiffLzwLoadBE64(const unsigned char *p)
{
	uint64_t v;
	memcpy(&v, p, 8);
	return __builtin_bswap64(v);
}

// Decodes one TIFF LZW strip (codes of 9-12 bits, most significant bit first, code width growing one code early
// as in libtiff; ClearCode 256, EndOfInformation 257; data ending without EOI is taken as EOI, as libtiff does).
// Returns the number of bytes written to out (at most out_size), or -1 for anything unusual (old-style LZW, data
// not starting with a clear code, undefined codes, more than 4096 table entries): the caller then decodes the
// strip with libtiff, which also reports the errors. in needs 8 readable bytes after in_size, out 16 writable
// bytes after out_size.
static inline long tiffLzwDecodeFast(const unsigned char *in, size_t in_size, unsigned char *out, size_t out_size)
{
	if (in_size >= 2 && in[0] == 0 && (in[1] & 1)) return -1;   // old-style (LSB-first) LZW
	uint32_t epos[4096];
	uint16_t elen[4096];
	const uint64_t nbits_in = (uint64_t)in_size * 8;
	uint64_t bp = 0;
	int width = 9, next = 258;
	size_t o = 0, prev_pos = 0, prev_len = 0;
	bool have_prev = false;
	while (o < out_size)
	{
		if (bp + width > nbits_in) break;
		unsigned code = (unsigned)((tiffLzwLoadBE64(in + (bp >> 3)) << (bp & 7)) >> (64 - width));
		bp += width;
		if (code == 256)
		{
			width = 9;
			next = 258;
			if (bp + width > nbits_in) break;
			code = (unsigned)((tiffLzwLoadBE64(in + (bp >> 3)) << (bp & 7)) >> (64 - width));
			bp += width;
			if (code == 257) break;
			if (code > 256) return -1;
			out[o] = (unsigned char)code;
			prev_pos = o;
			prev_len = 1;
			have_prev = true;
			o++;
			continue;
		}
		if (code == 257) break;
		if (!have_prev || next >= 4096) return -1;
		size_t len;
		if (code < 256)
		{
			out[o] = (unsigned char)code;
			len = 1;
		}
		else if ((int)code < next)
		{
			// the string lies wholly before o; 16-byte chunks may copy past its end (into the slack)
			const size_t src = epos[code];
			len = elen[code];
			const size_t n = (o + len <= out_size) ? len : out_size - o;
			unsigned char *d = out + o;
			const unsigned char *s = out + src;
			if (o - src >= 16)
				for (size_t k = 0; k < n; k += 16) memcpy(d + k, s + k, 16);
			else
				for (size_t k = 0; k < n; k++) d[k] = s[k];
		}
		else if ((int)code == next)
		{
			// the entry being defined: the previous string (which ends at o) and its first byte
			len = prev_len + 1;
			const size_t n = (o + len <= out_size) ? len : out_size - o;
			unsigned char *d = out + o;
			const unsigned char *s = out + prev_pos;
			for (size_t k = 0; k < n; k++) d[k] = s[k];
		}
		else
			return -1;
		// new entry: the previous string and the first byte of this one, which follows it in the output
		epos[next] = (uint32_t)prev_pos;
		elen[next] = (uint16_t)(prev_len + 1);
		next++;
		if (next == 511) width = 10;
		else if (next == 1023) width = 11;
		else if (next == 2047) width = 12;
		prev_pos = o;
		prev_len = len;
		o += len;
		if (o > out_size) o = out_size;
	}
	return (long)o;
}

#endif /* TIFF_LZW_FAST_H_ */
