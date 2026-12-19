//+------------------------------------------------------------------+
//|  ChartImageExtractor.mqh — Direct Chart Framebuffer Extractor    |
//|  ForgeAI Deep Learning Framework v0.9.0-rc1                       |
//+------------------------------------------------------------------+
#ifndef FORGEAI_CHARTIMAGEEXTRACTOR_MQH
#define FORGEAI_CHARTIMAGEEXTRACTOR_MQH

//+------------------------------------------------------------------+
//| Captura un grafico y devuelve un vector RGB normalizado [0,1]    |
//| con formato canal-mayor: [R..][G..][B..].                       |
//|                                                                  |
//| chart_id : 0 = grafico actual (ChartID()); si no, el id devuelto |
//|            por ChartID()/ChartFirst().                           |
//| outH/outW: resolucion destino (muestreo por vecino mas cercano). |
//|                                                                  |
//| Implementacion: ChartScreenShot() genera un BMP temporal en      |
//| MQL5\Files y se decodifica en memoria (24/32 bpp, filas          |
//| bottom-up o top-down). No usa ResourceReadImage() porque esa     |
//| funcion solo lee recursos creados con ResourceCreate() o         |
//| incrustados con #resource.                                       |
//|                                                                  |
//| Coste: escribir+leer un BMP del tamano de la ventana (~ms).      |
//| Uso previsto: una vez por vela, nunca en cada tick.              |
//+------------------------------------------------------------------+
class CChartImageExtractor {
private:
   static uint ReadU32(const uchar &buf[], const int offset) {
      return (uint)buf[offset] | ((uint)buf[offset+1] << 8) |
             ((uint)buf[offset+2] << 16) | ((uint)buf[offset+3] << 24);
   }

   static int ReadI32(const uchar &buf[], const int offset) {
      return (int)ReadU32(buf, offset);
   }

public:
   static bool Extract(const long chart_id, const int outH, const int outW,
                       vector &out_vector, const string tmpFile="forgeai_chart_tmp.bmp") {
      // Validar antes de multiplicar: 3*outH*outW en int desborda con valores
      // negativos o grandes y reservaba memoria absurda via cast a ulong.
      if(outH <= 0 || outW <= 0 || (long)outH * (long)outW > 16777216) return false;
      ulong totalSize = (ulong)3 * (ulong)outH * (ulong)outW;
      out_vector.Init(totalSize);
      out_vector.Fill(0.0);

      if(outH <= 0 || outW <= 0) return false;

      long cid = (chart_id == 0) ? ChartID() : chart_id;
      int shotW = (int)ChartGetInteger(cid, CHART_WIDTH_IN_PIXELS);
      int shotH = (int)ChartGetInteger(cid, CHART_HEIGHT_IN_PIXELS);
      if(shotW <= 0 || shotH <= 0) return false;

      string file = (StringLen(tmpFile) > 0) ? tmpFile : "forgeai_chart_tmp.bmp";
      if(!ChartScreenShot(cid, file, shotW, shotH, ALIGN_RIGHT)) return false;

      uchar raw[];
      int fh = INVALID_HANDLE;
      // ChartScreenShot() es asincrona: el BMP puede no existir aun.
      bool canSleep = (MQLInfoInteger(MQL_PROGRAM_TYPE) != PROGRAM_INDICATOR);
      for(int attempt = 0; attempt < 20; attempt++) {
         if(FileIsExist(file)) {
            fh = FileOpen(file, FILE_READ | FILE_BIN);
            if(fh != INVALID_HANDLE) break;
         }
         if(!canSleep) break;
         Sleep(50);
      }
      if(fh == INVALID_HANDLE) { FileDelete(file); return false; }
      ulong read = FileReadArray(fh, raw, 0, WHOLE_ARRAY);
      FileClose(fh);
      FileDelete(file);

      if(read < 54 || ArraySize(raw) < 54) return false;
      if(raw[0] != 'B' || raw[1] != 'M') return false;

      uint offBits       = ReadU32(raw, 10);
      int  bmpW          = ReadI32(raw, 18);
      int  bmpHRaw       = ReadI32(raw, 22);
      int  bpp           = (int)raw[28] | ((int)raw[29] << 8);
      uint compression   = ReadU32(raw, 30);

      if(bmpW <= 0 || bmpHRaw == 0) return false;
      if(bpp != 24 && bpp != 32) return false;
      if(compression != 0) return false;   // BI_RGB sin compresion

      bool topDown = (bmpHRaw < 0);
      int  srcH    = topDown ? -bmpHRaw : bmpHRaw;
      int  srcW    = bmpW;
      int  bytesPP = bpp / 8;
      int  stride  = ((bpp * srcW + 31) / 32) * 4;

      ulong need = (ulong)offBits + (ulong)stride * (ulong)srcH;
      if(need > (ulong)ArraySize(raw)) return false;

      int channelSpatial = outH * outW;
      int rawSize = ArraySize(raw);

      for(int y = 0; y < outH; y++) {
         int srcY = (y * srcH) / outH;
         if(srcY >= srcH) srcY = srcH - 1;
         int fileRow = topDown ? srcY : (srcH - 1 - srcY);

         for(int x = 0; x < outW; x++) {
            int srcX = (x * srcW) / outW;
            if(srcX >= srcW) srcX = srcW - 1;

            int off = (int)offBits + fileRow * stride + srcX * bytesPP;
            if(off < 0 || off + 2 >= rawSize) continue;

            double b = (double)raw[off]     / 255.0;
            double g = (double)raw[off + 1] / 255.0;
            double r = (double)raw[off + 2] / 255.0;

            int idx = y * outW + x;
            out_vector[0 * channelSpatial + idx] = r; // Canal R
            out_vector[1 * channelSpatial + idx] = g; // Canal G
            out_vector[2 * channelSpatial + idx] = b; // Canal B
         }
      }
      return true;
   }
};

#endif
