//+------------------------------------------------------------------+
//|  SecureIO.mqh — flujo en memoria + cifrado autenticado           |
//|                                                                  |
//|  Esquema: flujo de claves SHA-256 en modo contador (nonce unico  |
//|  por guardado) + etiqueta de autenticacion HMAC-like (cifrar y   |
//|  luego autenticar). Formato en disco: nonce(16) | cifrado | tag(32)|
//|  sin cabeceras ni marcas reconocibles.                           |
//|  Nota de seguridad: NO es cifrado AES-256 estandar FIPS, sino     |
//|  un cifrado de flujo ligero (XOR + SHA-256 CTR). La clave sale   |
//|  de un secreto compilado dentro del .ex5; protege contra lectura |
//|  casual/copia de archivos, no contra ingenieria inversa del .ex5.|
//+------------------------------------------------------------------+
#ifndef FORGEAI_SECUREIO_MQH
#define FORGEAI_SECUREIO_MQH

union FAI_DblBits { double d; ulong u; };

//--- Flujo en memoria (cuando esta activo, las funciones FAI_* no tocan el disco)
class CFAIStream
{
public:
   bool  active;
   uchar buf[];
   int   len, pos;
   CFAIStream() : active(false), len(0), pos(0) {}
   void BeginWrite() { active = true; len = 0; pos = 0; ArrayResize(buf, 0, 65536); }
   void BeginRead(const uchar &src[], const int n)
   {
      active = true; pos = 0; len = n;
      ArrayResize(buf, n);
      if(n > 0) ArrayCopy(buf, src, 0, 0, n);
   }
   void End() { active = false; }
   int  Take(uchar &out[])            // devuelve el contenido escrito y cierra el flujo
   {
      ArrayResize(out, len);
      if(len > 0) ArrayCopy(out, buf, 0, 0, len);
      int n = len;
      active = false;
      return n;
   }
};
CFAIStream g_fai;

//--- Primitivas de doble modo: memoria (g_fai.active) o archivo (handle)
bool FAI_WriteInt(const int fh, const int v)
{
   if(!g_fai.active) return FileWriteInteger(fh, v) > 0;
   int p = g_fai.len;
   ArrayResize(g_fai.buf, p + 4, 65536);
   for(int k = 0; k < 4; k++) g_fai.buf[p + k] = (uchar)((v >> (8 * k)) & 0xFF);
   g_fai.len = p + 4;
   return true;
}

bool FAI_ReadInt(const int fh, int &v)
{
   if(!g_fai.active)
   {
      if(FileIsEnding(fh)) return false;
      v = FileReadInteger(fh);
      return true;
   }
   if(g_fai.pos + 4 > g_fai.len) return false;
   uint u = 0;
   for(int k = 0; k < 4; k++) u |= ((uint)g_fai.buf[g_fai.pos + k]) << (8 * k);
   g_fai.pos += 4;
   v = (int)u;
   return true;
}

bool FAI_AtEnd(const int fh)
{
   return g_fai.active ? (g_fai.pos >= g_fai.len) : FileIsEnding(fh);
}

bool FAI_WriteDoubles(const int fh, const double &a[], const int n)
{
   if(n <= 0) return true;
   if(!g_fai.active) return FileWriteArray(fh, a, 0, n) == (uint)n;
   int p = g_fai.len;
   ArrayResize(g_fai.buf, p + 8 * n, 65536);
   FAI_DblBits b;
   for(int i = 0; i < n; i++)
   {
      b.d = a[i];
      for(int k = 0; k < 8; k++) g_fai.buf[p + 8 * i + k] = (uchar)((b.u >> (8 * k)) & 0xFF);
   }
   g_fai.len = p + 8 * n;
   return true;
}

bool FAI_ReadDoubles(const int fh, double &a[], const int n)
{
   if(n <= 0) return true;
   ArrayResize(a, n);
   if(!g_fai.active) return (int)FileReadArray(fh, a, 0, n) == n;
   if(g_fai.pos + 8 * n > g_fai.len) return false;
   FAI_DblBits b;
   for(int i = 0; i < n; i++)
   {
      ulong u = 0;
      for(int k = 0; k < 8; k++) u |= ((ulong)g_fai.buf[g_fai.pos + 8 * i + k]) << (8 * k);
      b.u = u;
      a[i] = b.d;
   }
   g_fai.pos += 8 * n;
   return true;
}

bool FAI_WriteStr(const int fh, const string s)
{
   uchar t[];
   int n = StringToCharArray(s, t, 0, WHOLE_ARRAY, CP_UTF8) - 1;   // sin el 0 final
   if(n < 0) n = 0;
   if(!FAI_WriteInt(fh, n)) return false;
   if(!g_fai.active) { if(n > 0) FileWriteArray(fh, t, 0, n); return true; }
   int p = g_fai.len;
   ArrayResize(g_fai.buf, p + n, 65536);
   for(int i = 0; i < n; i++) g_fai.buf[p + i] = t[i];
   g_fai.len = p + n;
   return true;
}

bool FAI_ReadStr(const int fh, string &s)
{
   int n = 0;
   if(!FAI_ReadInt(fh, n) || n < 0 || n > 65536) return false;
   if(n == 0) { s = ""; return true; }
   uchar t[];
   ArrayResize(t, n);
   if(!g_fai.active)
   {
      if((int)FileReadArray(fh, t, 0, n) != n) return false;
   }
   else
   {
      if(g_fai.pos + n > g_fai.len) return false;
      for(int i = 0; i < n; i++) t[i] = g_fai.buf[g_fai.pos + i];
      g_fai.pos += n;
   }
   s = CharArrayToString(t, 0, n, CP_UTF8);
   return true;
}

//--- Software SHA-256 Fallback
inline uint FAI_Ch(uint x, uint y, uint z) { return (x & y) ^ (~x & z); }
inline uint FAI_Maj(uint x, uint y, uint z) { return (x & y) ^ (x & z) ^ (y & z); }
inline uint FAI_ROR(uint x, uint n) { return (x >> n) | (x << (32 - n)); }
inline uint FAI_Sig0(uint x) { return FAI_ROR(x, 2) ^ FAI_ROR(x, 13) ^ FAI_ROR(x, 22); }
inline uint FAI_Sig1(uint x) { return FAI_ROR(x, 6) ^ FAI_ROR(x, 11) ^ FAI_ROR(x, 25); }
inline uint FAI_sig0(uint x) { return FAI_ROR(x, 7) ^ FAI_ROR(x, 18) ^ (x >> 3); }
inline uint FAI_sig1(uint x) { return FAI_ROR(x, 17) ^ FAI_ROR(x, 19) ^ (x >> 10); }

void FAI_Sha256Soft(const uchar &data[], uchar &out[])
{
   static const uint K[64] = {
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
      0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
      0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
      0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
      0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
   };

   uint h0=0x6a09e667, h1=0xbb67ae85, h2=0x3c6ef372, h3=0xa54ff53a;
   uint h4=0x510e527f, h5=0x9b05688c, h6=0x1f83d9ab, h7=0x5be0cd19;

   int len = ArraySize(data);
   int padLen = (len % 64 < 56) ? (56 - len % 64) : (120 - len % 64);
   int totalLen = len + padLen + 8;

   uchar p[];
   ArrayResize(p, totalLen);
   if(len > 0) ArrayCopy(p, data, 0, 0, len);
   p[len] = 0x80;
   for(int i = len + 1; i < len + padLen; i++) p[i] = 0x00;

   ulong bitLen64 = (ulong)len * 8;
   for(int i = 0; i < 8; i++) p[totalLen - 1 - i] = (uchar)((bitLen64 >> (i * 8)) & 0xFF);

   int blocks = totalLen / 64;
   for(int b = 0; b < blocks; b++)
   {
      uint w[64];
      int base = b * 64;
      for(int i = 0; i < 16; i++)
         w[i] = ((uint)p[base + i * 4] << 24) | ((uint)p[base + i * 4 + 1] << 16) |
                ((uint)p[base + i * 4 + 2] << 8) | ((uint)p[base + i * 4 + 3]);
      for(int i = 16; i < 64; i++)
         w[i] = FAI_sig1(w[i - 2]) + w[i - 7] + FAI_sig0(w[i - 15]) + w[i - 16];

      uint a = h0, e = h4;
      uint b_ = h1, f_ = h5;
      uint c = h2, g = h6;
      uint d = h3, h = h7;

      for(int i = 0; i < 64; i++)
      {
         uint T1 = h + FAI_Sig1(e) + FAI_Ch(e, f_, g) + K[i] + w[i];
         uint T2 = FAI_Sig0(a) + FAI_Maj(a, b_, c);
         h = g; g = f_; f_ = e; e = d + T1;
         d = c; c = b_; b_ = a; a = T1 + T2;
      }

      h0 += a; h1 += b_; h2 += c; h3 += d;
      h4 += e; h5 += f_; h6 += g; h7 += h;
   }

   ArrayResize(out, 32);
   uint H[8]; H[0]=h0; H[1]=h1; H[2]=h2; H[3]=h3; H[4]=h4; H[5]=h5; H[6]=h6; H[7]=h7;
   for(int i = 0; i < 8; i++)
   {
      out[i * 4]     = (uchar)((H[i] >> 24) & 0xFF);
      out[i * 4 + 1] = (uchar)((H[i] >> 16) & 0xFF);
      out[i * 4 + 2] = (uchar)((H[i] >> 8) & 0xFF);
      out[i * 4 + 3] = (uchar)(H[i] & 0xFF);
   }
}

//--- Criptografia
bool FAI_Sha256(const uchar &data[], uchar &out[])
{
   // CryptEncode(method, data, key, result): the hash goes into `out`.
   // A previous version passed (data, out, nokey), so `out` was used as the
   // key and the native hash was written to a throw-away array. The check
   // then always failed and every hash silently used the software fallback.
   uchar nokey[];
   ArrayResize(nokey, 0);
   if(CryptEncode(CRYPT_HASH_SHA256, data, nokey, out) == 32 && ArraySize(out) == 32)
      return true;
   FAI_Sha256Soft(data, out);
   return (ArraySize(out) == 32);
}

void FAI_DeriveKey(const string secret, const string label, uchar &key[])
{
   uchar in[];
   StringToCharArray(secret + "|" + label, in, 0, WHOLE_ARRAY, CP_UTF8);
   FAI_Sha256(in, key);
   if(ArraySize(key) < 32) { ArrayResize(key, 32); ArrayInitialize(key, 0); }
}

string FAI_HashName(const string secret, const string kind, const string symbol)
{
   uchar in[], h[];
   StringToCharArray(secret + "#" + kind + "#" + symbol, in, 0, WHOLE_ARRAY, CP_UTF8);
   FAI_Sha256(in, h);
   string s = "";
   int n = MathMin(10, ArraySize(h));
   for(int i = 0; i < n; i++) s += StringFormat("%02x", h[i]);
   return s + ".dat";
}

void FAI_MakeNonce(uchar &nonce[])
{
   static ulong ctr = 0;
   ctr++;
   uchar seed[40];
   ulong a = GetMicrosecondCount(), b = GetTickCount64(), c = (ulong)TimeLocal();
   ulong d = ((ulong)MathRand() << 30) ^ ((ulong)MathRand() << 15) ^ (ulong)MathRand();
   ulong parts[5];
   parts[0] = a; parts[1] = b; parts[2] = c; parts[3] = d; parts[4] = ctr;
   for(int i = 0; i < 5; i++)
      for(int k = 0; k < 8; k++) seed[i * 8 + k] = (uchar)((parts[i] >> (8 * k)) & 0xFF);
   uchar h[];
   FAI_Sha256(seed, h);
   ArrayResize(nonce, 16);
   int nH = ArraySize(h);
   for(int i = 0; i < 16; i++) nonce[i] = (i < nH) ? h[i] : (uchar)(i * 17);
}

void FAI_Xor(uchar &data[], const int n, const uchar &kEnc[], const uchar &nonce[])
{
   if(ArraySize(kEnc) < 32 || ArraySize(nonce) < 16) return;
   uchar in[52], ks[];
   for(int k = 0; k < 32; k++) in[k] = kEnc[k];
   for(int k = 0; k < 16; k++) in[32 + k] = nonce[k];
   int blocks = (n + 31) / 32;
   for(int b = 0; b < blocks; b++)
   {
      in[48] = (uchar)(b & 0xFF);         in[49] = (uchar)((b >> 8) & 0xFF);
      in[50] = (uchar)((b >> 16) & 0xFF); in[51] = (uchar)((b >> 24) & 0xFF);
      FAI_Sha256(in, ks);
      if(ArraySize(ks) < 32) continue;
      int base = b * 32, m = MathMin(32, n - base);
      for(int j = 0; j < m; j++) data[base + j] ^= ks[j];
   }
}

void FAI_Mac(const uchar &kMac[], const uchar &nonce[], const uchar &cipher[], const int n, uchar &tag[])
{
   if(ArraySize(kMac) < 32 || ArraySize(nonce) < 16) { ArrayResize(tag, 32); ArrayInitialize(tag, 0); return; }
   uchar in[], inner[], outer[];
   ArrayResize(in, 48 + n);
   for(int k = 0; k < 32; k++) in[k] = kMac[k];
   for(int k = 0; k < 16; k++) in[32 + k] = nonce[k];
   if(n > 0 && ArraySize(cipher) >= n) ArrayCopy(in, cipher, 48, 0, n);
   FAI_Sha256(in, inner);
   if(ArraySize(inner) < 32) { ArrayResize(inner, 32); ArrayInitialize(inner, 0); }
   ArrayResize(outer, 64);
   for(int k = 0; k < 32; k++) { outer[k] = kMac[k]; outer[32 + k] = inner[k]; }
   FAI_Sha256(outer, tag);
   if(ArraySize(tag) < 32) { ArrayResize(tag, 32); ArrayInitialize(tag, 0); }
}

// Escritura atomica y cifrada: .tmp -> FileMove
bool FAI_WriteSecure(const string name, const int flags, const string secret, const string label,
                     const uchar &plain[], const int n)
{
   uchar kEnc[], kMac[], nonce[], c[], tag[], f[];
   FAI_DeriveKey(secret, "e|" + label, kEnc);
   FAI_DeriveKey(secret, "m|" + label, kMac);
   if(ArraySize(kEnc) < 32 || ArraySize(kMac) < 32) return false;

   FAI_MakeNonce(nonce);
   ArrayResize(c, n);
   if(n > 0 && ArraySize(plain) >= n) ArrayCopy(c, plain, 0, 0, n);
   FAI_Xor(c, n, kEnc, nonce);
   FAI_Mac(kMac, nonce, c, n, tag);
   if(ArraySize(tag) < 32) return false;

   ArrayResize(f, 16 + n + 32);
   ArrayCopy(f, nonce, 0, 0, 16);
   if(n > 0) ArrayCopy(f, c, 16, 0, n);
   ArrayCopy(f, tag, 16 + n, 0, 32);

   string tmp = name + ".tmp";
   int fh = FileOpen(tmp, FILE_WRITE | FILE_BIN | flags);
   if(fh == INVALID_HANDLE) return false;
   int total = ArraySize(f);
   bool ok = (FileWriteArray(fh, f, 0, total) == (uint)total);
   FileClose(fh);
   if(!ok || !FileMove(tmp, flags, name, FILE_REWRITE | flags)) { FileDelete(tmp, flags); return false; }
   return true;
}

// Aviso de runtime para formato SecureIO v3
inline void FAI_SecureIO_RuntimeNotice(const string filename = "")
{
   static bool warned = false;
   if(!warned)
   {
      PrintFormat("[ForgeAI Notice] SecureIO v3 loaded%s: Lightweight SHA-256 keystream obfuscation (non-AES). Protects model files against casual copying/sharing, not binary decompilation.",
                  (filename != "" ? " (" + filename + ")" : ""));
      warned = true;
   }
}

// false = no existe, clave incorrecta, archivo manipulado o truncado
bool FAI_ReadSecure(const string name, const int flags, const string secret, const string label,
                    uchar &plain[], int &n)
{
   FAI_SecureIO_RuntimeNotice(name);
   n = 0;
   int fh = FileOpen(name, FILE_READ | FILE_BIN | flags);
   if(fh == INVALID_HANDLE) return false;
   int total = (int)FileSize(fh);
   if(total < 48) { FileClose(fh); return false; }
   uchar f[];
   ArrayResize(f, total);
   bool ok = ((int)FileReadArray(fh, f, 0, total) == total);
   FileClose(fh);
   if(!ok) return false;

   int len = total - 48;
   uchar kEnc[], kMac[], nonce[], c[], tag[];
   FAI_DeriveKey(secret, "e|" + label, kEnc);
   FAI_DeriveKey(secret, "m|" + label, kMac);
   if(ArraySize(kEnc) < 32 || ArraySize(kMac) < 32) return false;

   ArrayResize(nonce, 16);
   for(int i = 0; i < 16; i++) nonce[i] = f[i];
   ArrayResize(c, len);
   if(len > 0) ArrayCopy(c, f, 0, 16, len);
   FAI_Mac(kMac, nonce, c, len, tag);
   if(ArraySize(tag) < 32 || ArraySize(f) < 16 + len + 32) return false;

   int diff = 0;
   for(int i = 0; i < 32; i++) diff |= (int)(tag[i] ^ f[16 + len + i]);
   if(diff != 0) return false;

   FAI_Xor(c, len, kEnc, nonce);
   ArrayResize(plain, len);
   if(len > 0) ArrayCopy(plain, c, 0, 0, len);
   n = len;
   return true;
}

#endif
