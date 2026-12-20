// Runs the app's two frozen checks of a view (tests/ui/contracts/conformance.test.js and view_contract.test.js,
// unmodified) on a hostile view that is NOT under ui/adapters/: a scratch copy of ui/ and of the two suites is made
// in the temporary directory, the hostile file is put into the copy's ui/adapters/ and named first in the copy's
// index.js, and the suites are run there. Nothing in the repository is written.
//
//   frozenChecks('reaches_host.js') -> { conformance: { failed: [test names] , output }, contract: { failed: [...], output } }
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const APP = path.join(__dirname, '..', '..', '..');
const VIEWS = path.join(__dirname, 'views');

function frozenChecks(hostile) {
  const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'proninv-hostile-'));
  try {
    fs.cpSync(path.join(APP, 'ui'), path.join(scratch, 'ui'), { recursive: true });
    fs.mkdirSync(path.join(scratch, 'tests', 'ui'), { recursive: true });
    fs.cpSync(path.join(APP, 'tests', 'ui', 'contracts'), path.join(scratch, 'tests', 'ui', 'contracts'), { recursive: true });
    for (const f of ['dom.js', 'capabilities.fixture.json']) fs.copyFileSync(path.join(APP, 'tests', 'ui', f), path.join(scratch, 'tests', 'ui', f));
    fs.copyFileSync(path.join(VIEWS, hostile), path.join(scratch, 'ui', 'adapters', hostile));
    // the copy's index.js: the hostile view first, then the views the real one names
    const listed = [];
    new Function('CardUI', fs.readFileSync(path.join(APP, 'ui', 'adapters', 'index.js'), 'utf8'))({ views: { load: (files) => listed.push(...files) } });
    fs.writeFileSync(path.join(scratch, 'ui', 'adapters', 'index.js'), `CardUI.views.load(${JSON.stringify([hostile, ...listed])});\n`);
    const run = (suite) => {
      // A test runner started from inside a test reports to its parent and prints nothing: this one is its own run.
      const env = { ...process.env };
      delete env.NODE_TEST_CONTEXT;
      const r = spawnSync(process.execPath, ['--test', '--test-reporter=tap', path.join(scratch, 'tests', 'ui', 'contracts', suite)], { encoding: 'utf8', timeout: 60000, env });
      const output = `${r.stdout || ''}${r.stderr || ''}`;
      const out = { status: r.status, failed: [...output.matchAll(/^not ok \d+ - (.*)$/gm)].map((m) => m[1]), passed: [...output.matchAll(/^ok \d+ - (.*)$/gm)].map((m) => m[1]), output };
      // A run that reports no test at all is not a pass.
      if (!out.failed.length && !out.passed.length) throw new Error(`${suite}: the frozen suite reported no test (status ${r.status}): ${output.slice(0, 400)}`);
      return out;
    };
    return { conformance: run('conformance.test.js'), contract: run('view_contract.test.js') };
  } finally { fs.rmSync(scratch, { recursive: true, force: true }); }
}

module.exports = { frozenChecks };

if (require.main === module) {
  for (const f of process.argv.slice(2)) {
    const r = frozenChecks(f);
    console.log(`== ${f}\n conformance: status ${r.conformance.status}, failed ${JSON.stringify(r.conformance.failed)}\n contract: status ${r.contract.status}, failed ${JSON.stringify(r.contract.failed)}`);
    const why = [...`${r.conformance.output}\n${r.contract.output}`.matchAll(/^\s+(?:error|message): (.*)$/gm)].map((m) => m[1].slice(0, 260));
    console.log(' why:', JSON.stringify([...new Set(why)].slice(0, 6), null, 1));
  }
}
