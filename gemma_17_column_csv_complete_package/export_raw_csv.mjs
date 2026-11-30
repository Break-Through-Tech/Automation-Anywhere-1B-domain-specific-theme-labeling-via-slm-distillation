import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook } from '@oai/artifact-tool';

const root = path.dirname(new URL(import.meta.url).pathname);
const matrix = JSON.parse(await fs.readFile(path.join(root, 'raw_records_matrix.json'), 'utf8'));
if (matrix.length !== 5501 || matrix.some(row => row.length !== 17)) {
  throw new Error('Expected exactly 5,500 records and 17 columns');
}
for (const row of matrix.slice(1)) {
  for (const index of [6,8,9,10,11,12,13,14,15,16]) {
    if (typeof row[index] !== 'number' || !Number.isFinite(row[index])) throw new Error('Missing or nonnumeric metric');
  }
  if (Math.abs(row[12] - (row[9]+row[10]+row[11])/3) > 1e-12) throw new Error('Composite mismatch');
}
const workbook = Workbook.create();
const sheet = workbook.worksheets.add('Raw data');
sheet.getRange(`A1:Q${matrix.length}`).values = matrix;
workbook.recalculate();
console.log((await workbook.inspect({kind:'table',range:'Raw data!G1:Q5',include:'values',
  tableMaxRows:5,tableMaxCols:11,maxChars:2500})).ndjson);
const savedValues = sheet.getRange(`A1:Q${matrix.length}`).values;
if (savedValues.length !== matrix.length || savedValues.some(row => row.length !== 17)) throw new Error('Artifact range shape mismatch');
// RFC 4180 CSV preserves the user's exact 17-column raw-data format.
const field = value => {
  const text = String(value);
  return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"','""') + '"' : text;
};
const csv = savedValues.map(row => row.map(field).join(',')).join('\r\n')+'\r\n';
const output = path.join(root,'gemma3_4b_raw_100clusters_17columns.csv');
await fs.writeFile(output,csv,'utf8');
console.log(JSON.stringify({output,records:matrix.length-1,columns:17,bytes:Buffer.byteLength(csv)}));
