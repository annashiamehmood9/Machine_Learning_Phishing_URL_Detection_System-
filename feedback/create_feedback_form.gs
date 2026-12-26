/**
 * Creates the Google Form for user feedback on the phishing URL checker
 * (Unit 25 Machine Learning, questionnaire in Appendix C of the report).
 *
 * How to use:
 *   1. Go to https://script.google.com and click "New project".
 *   2. Delete the sample code, paste all of this file, and click Save.
 *   3. Choose the function createFeedbackForm at the top and click Run.
 *   4. Allow access when Google asks (it needs permission to create a Form and a Sheet).
 *   5. Open "Execution log" to copy the links: the respondent link is the one to send.
 *
 * The phishing-style links are written with [.] so nobody can click them by accident.
 */
function createFeedbackForm() {
  var form = FormApp.create('Phishing URL Checker: User Feedback');
  form.setDescription(
    'Thank you for helping me test my phishing URL checker, a machine learning tool I built for my ' +
    'Unit 25 Machine Learning assignment.\n\n' +
    'The tool gives each link a risk score from 0 (safe) to 1 (phishing). It looks only at the website ' +
    'name in the link, so it never opens the page.\n\n' +
    'Please read the test results on the next page and answer 8 short questions. It takes about 5 minutes. ' +
    'Your first name is optional, and your answers will only be used in my assignment.');
  form.setCollectEmail(false);
  form.setAllowResponseEdits(false);
  form.setProgressBar(true);
  form.setConfirmationMessage('Thank you, your feedback has been recorded.');

  // ---------------------------------------------------------------- about you
  form.addTextItem()
    .setTitle('First name (optional)');
  form.addMultipleChoiceItem()
    .setTitle('Which best describes you?')
    .setChoiceValues(['IT or security professional', 'Office or administrative staff',
                      'Student', 'Customer support'])
    .showOtherOption(true)
    .setRequired(true);

  // ---------------------------------------------------------------- the tool's results
  form.addPageBreakItem()
    .setTitle('How the tool performed')
    .setHelpText('I ran the tool on 12 links I wrote myself: 6 genuine websites and 6 fake links that ' +
                 'copy common scams in Pakistan. These are the real results from the program.');
  form.addSectionHeaderItem()
    .setTitle('Results on the 12 test links')
    .setHelpText(
      'GENUINE WEBSITES\n' +
      '• www.google[.]com/search?q=machine+learning  →  risk 0.23  →  safe  ✔\n' +
      '• en.wikipedia[.]org/wiki/Phishing  →  risk 0.70  →  PHISHING  ✘ (false alarm)\n' +
      '• www.daraz[.]pk/smartphones  →  risk 0.28  →  safe  ✔\n' +
      '• www.bbc[.]co.uk/news/technology  →  risk 0.00  →  safe  ✔\n' +
      '• github[.]com/scikit-learn/scikit-learn  →  risk 0.20  →  safe  ✔\n' +
      '• www.hbl[.]com/personal/cards  →  risk 0.02  →  safe  ✔\n\n' +
      'FAKE (PHISHING-STYLE) LINKS\n' +
      '• paypal-account-verify.secure-login-update[.]xyz/webscr?cmd=login  →  risk 1.00  →  PHISHING  ✔\n' +
      '• 192.168.45[.]10/bank/login.php?user=confirm  →  risk 1.00  →  PHISHING  ✔\n' +
      '• meezan-bank-online-unlock.firebaseapp[.]com/verify  →  risk 1.00  →  PHISHING  ✔\n' +
      '• free-bonus-easypaisa-lucky-draw[.]top/claim?id=88231  →  risk 0.96  →  PHISHING  ✔\n' +
      '• appleid.apple.com.account-locked[.]gq/signin  →  risk 0.99  →  PHISHING  ✔\n' +
      '• secure01-hbl-billing.web[.]app/update/password  →  risk 1.00  →  PHISHING  ✔\n\n' +
      'Result: 11 of 12 correct. Average time to check one link: 8.8 milliseconds.\n' +
      'A link is marked PHISHING when its risk score is 0.5 or higher, and this threshold can be changed. ' +
      'At the moment the tool runs from the command line: you type the link after the program name.');

  // ---------------------------------------------------------------- questions 1 to 5 (scale)
  form.addPageBreakItem()
    .setTitle('Your opinion')
    .setHelpText('Questions 1 to 5: 1 = strongly disagree, 5 = strongly agree.');
  var scale = [
    'Q1. The tool\'s output (the risk score and verdict for each link) is easy to read and understand.',
    'Q2. The risk score helps me judge how dangerous a link is.',
    'Q3. The tool gives its answer quickly enough for everyday use.',
    'Q4. I would trust a PHISHING verdict enough not to open the link.',
    'Q5. I would want to see the reasons why a link was flagged.'
  ];
  for (var i = 0; i < scale.length; i++) {
    form.addScaleItem()
      .setTitle(scale[i])
      .setBounds(1, 5)
      .setLabels('Strongly disagree', 'Strongly agree')
      .setRequired(true);
  }

  // ---------------------------------------------------------------- questions 6 to 8 (written)
  form.addParagraphTextItem()
    .setTitle('Q6. The tool wrongly flagged en.wikipedia.org. If it flagged a genuine site that you use, ' +
              'how would that affect your trust in it? Which sites would you worry about?')
    .setRequired(true);
  form.addMultipleChoiceItem()
    .setTitle('Q7. Where would this tool help you most?')
    .setChoiceValues(['Email', 'Web browser', 'SMS', 'WhatsApp'])
    .showOtherOption(true)
    .setRequired(true);
  form.addParagraphTextItem()
    .setTitle('Q8. What one change would make the tool more useful to you?')
    .setRequired(true);

  // ---------------------------------------------------------------- responses sheet + links
  var sheet = SpreadsheetApp.create('Phishing URL Checker: Feedback Responses');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());

  Logger.log('SEND THIS LINK to respondents: ' + form.getPublishedUrl());
  Logger.log('Edit the form here: ' + form.getEditUrl());
  Logger.log('Responses sheet: ' + sheet.getUrl());
}
