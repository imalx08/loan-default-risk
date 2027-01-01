
(() => {
    const form = $('f');

    const el = (tag, value) => {
        const element = document.createElement(tag);
        if (value != null) element.textContent = value;
        return element;
    };

    const panel = (title, html) => {
        const section = el('section');
        section.innerHTML = '<h2>' + title + '</h2>' + html;
        document.body.insertBefore(
            section,
            $('hist').closest('section')
        );
        return section;
    };

    const read = () => {
        const data = Object.fromEntries(new FormData(form));

        if (data.mort_acc === '') {
            delete data.mort_acc;
        }

        return data;
    };

    const save = (name, rows) => {
        const csv = rows.map(row =>
            row.map(value =>
                '"' + String(value).replace(/"/g, '""') + '"'
            ).join(',')
        ).join('\r\n');

        const url = URL.createObjectURL(
            new Blob([csv], { type: 'text/csv;charset=utf-8' })
        );

        const link = el('a');
        link.href = url;
        link.download = name;
        link.click();

        setTimeout(() => URL.revokeObjectURL(url), 1000);
    };

    // Parse CSV while respecting quoted commas,
    // escaped quotes and line breaks inside fields.
    function parseCSV(input) {
        const rows = [];

        let row = [];
        let field = '';
        let quoted = false;
        let afterQuote = false;

        for (let i = 0; i < input.length; i++) {
            const char = input[i];

            if (quoted) {
                if (char === '"') {
                    if (input[i + 1] === '"') {
                        field += '"';
                        i++;
                    } else {
                        quoted = false;
                        afterQuote = true;
                    }
                } else if (char === '\r' && input[i + 1] === '\n') {
                    field += '\r\n';
                    i++;
                } else {
                    field += char;
                }

                continue;
            }

            if (afterQuote) {
                if (char === ',') {
                    row.push(field);
                    field = '';
                    afterQuote = false;
                } else if (char === '\r' || char === '\n') {
                    row.push(field);
                    rows.push(row);

                    row = [];
                    field = '';
                    afterQuote = false;

                    if (char === '\r' && input[i + 1] === '\n') {
                        i++;
                    }
                } else {
                    throw new Error(
                        `Unexpected character after a quoted field at position ${i + 1}.`
                    );
                }

                continue;
            }

            if (char === '"') {
                if (field.length !== 0) {
                    throw new Error(
                        `Unexpected quote inside an unquoted field at position ${i + 1}.`
                    );
                }

                quoted = true;
            } else if (char === ',') {
                row.push(field);
                field = '';
            } else if (char === '\r' || char === '\n') {
                row.push(field);
                rows.push(row);

                row = [];
                field = '';

                if (char === '\r' && input[i + 1] === '\n') {
                    i++;
                }
            } else {
                field += char;
            }
        }

        if (quoted) {
            throw new Error('CSV contains an unclosed quoted field.');
        }

        if (field.length || row.length || afterQuote) {
            row.push(field);
            rows.push(row);
        }

        return rows;
    }

    // Validate the CSV structure before sending data to the API.
    function validateCSV(input) {
        const rows = parseCSV(input)
            .filter(row => row.some(value => value.trim() !== ''));

        if (rows.length < 2) {
            throw new Error(
                'CSV must contain a header row and at least one applicant.'
            );
        }

        const headers = rows[0].map((value, index) =>
            index === 0
                ? value.trim().replace(/^\uFEFF/, '')
                : value.trim()
        );

        if (headers.some(header => !header)) {
            throw new Error('CSV contains an empty column name.');
        }

        if (new Set(headers).size !== headers.length) {
            throw new Error('CSV contains duplicate column names.');
        }

        const expected = Array.from(form.elements)
            .filter(element => element.name)
            .map(element => element.name);

        const missing = expected.filter(
            name => !headers.includes(name)
        );

        const unexpected = headers.filter(
            name => !expected.includes(name)
        );

        if (missing.length || unexpected.length) {
            const messages = [];

            if (missing.length) {
                messages.push(
                    'Missing columns: ' + missing.join(', ')
                );
            }

            if (unexpected.length) {
                messages.push(
                    'Unexpected columns: ' + unexpected.join(', ')
                );
            }

            throw new Error(messages.join('. ') + '.');
        }

        const dataRows = rows.slice(1);

        if (dataRows.length > 200) {
            throw new Error(
                'Maximum 200 applicants allowed per upload.'
            );
        }

        const people = dataRows.map((values, index) => {
            const rowNumber = index + 2;

            if (values.length !== headers.length) {
                throw new Error(
                    `Row ${rowNumber} has ${values.length} values; expected ${headers.length}.`
                );
            }

            const person = {};

            headers.forEach((header, column) => {
                const value = values[column].trim();

                if (header === 'mort_acc' && value === '') {
                    return;
                }

                if (value === '') {
                    throw new Error(
                        `Row ${rowNumber}: ${header} cannot be empty.`
                    );
                }

                person[header] = value;
            });

            return person;
        });

        return people;
    }

    // What-if analysis.
    panel(
        'What if?',
        '<p>Move a slider to see how the estimate changes. These trials aren’t saved.</p><div class="g" id="sl"></div><p id="wr" role="status"></p>'
    );

    const sliders = [
        ['loan_amnt', 500, 40000, 500],
        ['annual_inc', 10000, 250000, 1000],
        ['dti', 0, 60, 1],
        ['fico_range_low', 600, 850, 5],
        ['revol_util', 0, 120, 1]
    ];

    let timer;
    let sequence = 0;

    sliders.forEach(([key, min, max, step]) => {
        const input = form.elements[key];
        const label = el('label');
        const range = el('input');
        const output = el('span');

        range.type = 'range';

        Object.assign(range, {
            min,
            max,
            step,
            value: input.value
        });

        const labelText = input.parentElement.firstChild.textContent;

        output.textContent = labelText + ': ' + input.value;

        label.append(output, range);
        $('sl').append(label);

        const sync = value => {
            output.textContent = labelText + ': ' + value;
        };

        range.oninput = () => {
            input.value = range.value;
            sync(range.value);

            clearTimeout(timer);

            timer = setTimeout(async () => {
                const current = ++sequence;

                try {
                    const result = await api(
                        '/api/score?log=false',
                        read()
                    );

                    if (current === sequence) {
                        $('wr').textContent =
                            pc(result.risk) +
                            ' · ' + result.band + ' risk' +
                            (result.unusual.length
                                ? ' (unusual inputs)'
                                : '');
                    }
                } catch (error) {
                    $('wr').textContent = error.message;
                }
            }, 250);
        };

        input.addEventListener('input', () => {
            range.value = input.value;
            sync(input.value);
        });
    });

    // Scenario comparison.
    panel(
        'Compare scenarios',
        '<button type="button" id="pin">Save current inputs</button><table id="cmp"></table>'
    );

    const saved = [];

    $('pin').onclick = async () => {
        try {
            const data = read();
            const result = await api('/api/score?log=false', data);

            saved.push([
                saved.length + 1,
                data.loan_amnt,
                data.term,
                data.annual_inc,
                data.fico_range_low,
                pc(result.risk)
            ]);

            table('cmp', [
                ['#', 'Loan', 'Term', 'Income', 'FICO', 'Risk'],
                ...saved
            ]);
        } catch (error) {
            $('cmp').textContent = error.message;
        }
    };

    // Repayment and possible loss calculator.
    panel(
        'Repayment and possible loss',
        '<p>Simple arithmetic using your own rate and loss assumptions.</p><div class="g"><label>Yearly interest %<input id="rate" type="number" value="12" min="0"></label><label>Share lost if unpaid %<input id="lgd" type="number" value="60" min="0" max="100"></label></div><button type="button" id="calc">Calculate</button><p id="money" role="status"></p>'
    );

    $('calc').onclick = async () => {
        try {
            const data = read();
            const result = await api('/api/score?log=false', data);

            const principal = +data.loan_amnt;
            const months = parseInt(data.term);
            const interest = +$('rate').value / 1200;
            const lossGivenDefault = +$('lgd').value;

            if (
                !Number.isFinite(interest) ||
                interest < 0 ||
                !Number.isFinite(lossGivenDefault) ||
                lossGivenDefault < 0 ||
                lossGivenDefault > 100
            ) {
                throw new Error('Enter valid interest and loss percentages.');
            }

            const payment = interest
                ? principal * interest /
                  (1 - (1 + interest) ** -months)
                : principal / months;

            const money = value =>
                '$' + value.toLocaleString(undefined, {
                    maximumFractionDigits: 0
                });

            $('money').textContent =
                `Monthly payment ${money(payment)} · ` +
                `Total interest ${money(payment * months - principal)} · ` +
                `Rough expected loss ${money(
                    result.risk * principal * lossGivenDefault / 100
                )}`;
        } catch (error) {
            $('money').textContent = error.message;
        }
    };

    // Batch applicant scoring.
    panel(
        'Score many applicants',
        '<p>Upload a CSV of up to 200 rows. Start from the template.</p><button type="button" id="tpl">Download template</button> <input type="file" id="bf" accept=".csv,text/csv" aria-label="Applicants CSV"><p id="bs" role="status"></p><table id="bt"></table>'
    );

    $('tpl').onclick = () => {
        const data = Object.fromEntries(new FormData(form));
        save('template.csv', [
            Object.keys(data),
            Object.values(data)
        ]);
    };

    $('bf').onchange = async event => {
        const file = event.target.files[0];

        if (!file) return;

        $('bs').textContent = 'Validating CSV…';
        $('bt').replaceChildren();

        try {
            if (!file.name.toLowerCase().endsWith('.csv')) {
                throw new Error('Please select a CSV file.');
            }

            const people = validateCSV(await file.text());

            $('bs').textContent =
                `Validated ${people.length} applicants. Scoring…`;

            const results = await api('/api/batch', people);

            const output = [
                ['Row', 'Risk', 'Band', 'Unusual inputs'],
                ...results.map((result, index) => [
                    index + 1,
                    pc(result.risk),
                    result.band,
                    result.unusual
                ])
            ];

            table('bt', output.slice(0, 21));

            $('bs').textContent =
                `${results.length} applicants scored successfully. First 20 shown below. `;

            const download = el('button', 'Download all results');
            download.type = 'button';
            download.onclick = () => save('results.csv', output);

            $('bs').append(download);

        } catch (error) {
            $('bs').textContent = error.message;
            $('bt').replaceChildren();
        } finally {
            event.target.value = '';
        }
    };

    // Audit history controls.
    const historySection = $('hist').closest('section');

    const exportHistory = el('button', 'Download history');
    const clearHistory = el('button', 'Clear history');

    historySection.append(exportHistory, ' ', clearHistory);

    exportHistory.onclick = async () => {
        try {
            const history = await api('/api/history');

            save('history.csv', [
                ['time', 'risk', 'band', 'model'],
                ...history.map(item => [
                    item.at,
                    item.risk,
                    item.band,
                    item.model
                ])
            ]);
        } catch (error) {
            alert(error.message);
        }
    };

    let confirmClear = false;

    clearHistory.onclick = async () => {
        if (!confirmClear) {
            confirmClear = true;
            clearHistory.textContent = 'Press again to clear';
            return;
        }

        try {
            await fetch('/api/history', {
                method: 'DELETE'
            });

            confirmClear = false;
            clearHistory.textContent = 'Clear history';

            history_();
        } catch (error) {
            alert('Could not clear history.');
        }
    };

    // Model summary.
    panel(
        'Model summary',
        '<table id="card"></table>'
    );

    api('/api/card')
        .then(data => table('card', Object.entries(data)))
        .catch(error => {
            $('card').textContent = error.message;
        });

    // Calibration chart.
    api('/api/model')
        .then(model => {
            const section = $('acc').closest('section');
            const max = Math.max(
                ...model.risk_tenths.flatMap(group => [
                    group.actual,
                    group.predicted
                ])
            );

            const box = el('div');

            box.append(
                el('p', 'Solid bar: actual default rate. Outline: predicted.')
            );

            model.risk_tenths.forEach((group, index) => {
                for (const [value, solid] of [
                    [group.actual, true],
                    [group.predicted, false]
                ]) {
                    const bar = el('div');

                    bar.title =
                        'Group ' + (index + 1) + ': ' + pc(value);

                    bar.style.cssText =
                        `height:7px;width:${value / max * 100}%;` +
                        `border:1px solid var(--a);` +
                        (solid
                            ? 'background:var(--a)'
                            : 'margin-bottom:6px');

                    box.append(bar);
                }
            });

            section.append(box);
        })
        .catch(() => {});

    // Example profiles.
    {
        const bar = el('p');
        bar.append('Try an example: ');

        const set = values => {
            for (const [key, value] of Object.entries(values)) {
                const input = $('f').elements[key];
                input.value = value;
                input.dispatchEvent(new Event('input'));
            }
        };

        [
            [
                'Stronger profile',
                {
                    loan_amnt: 5000,
                    annual_inc: 120000,
                    dti: 8,
                    fico_range_low: 790,
                    revol_util: 12,
                    term: '36 months'
                }
            ],
            [
                'Weaker profile',
                {
                    loan_amnt: 30000,
                    annual_inc: 35000,
                    dti: 35,
                    fico_range_low: 660,
                    revol_util: 92,
                    term: '60 months'
                }
            ]
        ].forEach(([name, values]) => {
            const button = el('button', name);
            button.type = 'button';
            button.onclick = () => set(values);
            bar.append(button, ' ');
        });

        const reset = el('button', 'Reset');
        reset.type = 'button';

        reset.onclick = () => {
            $('f').reset();

            [...$('f').elements].forEach(input => {
                input.dispatchEvent(new Event('input'));
            });
        };

        bar.append(reset);
        $('f').before(bar);
    }
})();
