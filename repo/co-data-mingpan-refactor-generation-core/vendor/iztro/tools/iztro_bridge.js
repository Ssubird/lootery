#!/usr/bin/env node
"use strict";

// Small Node.js bridge to expose iztro (TS -> lib) to Python.
// Usage:
//   node tools/iztro_bridge.js '{"type":"solar","dateStr":"2024-10-09","timeIndex":11,"gender":"male","language":"zh-CN"}'

const path = require("path");

function fail(msg, code = 1) {
  console.error(JSON.stringify({ error: String(msg) }));
  process.exit(code);
}

function safeStar(s) {
  if (!s) return undefined;
  return {
    name: s.name,
    type: s.type,
    scope: s.scope,
    brightness: s.brightness,
    mutagen: s.mutagen,
  };
}

function safeStarGrid(grid) {
  if (!grid) return undefined;
  return grid.map((row) => row.map((s) => safeStar(s)));
}

function safePalace(p) {
  return {
    index: p.index,
    name: p.name,
    isBodyPalace: p.isBodyPalace,
    isOriginalPalace: p.isOriginalPalace,
    heavenlyStem: p.heavenlyStem,
    earthlyBranch: p.earthlyBranch,
    majorStars: (p.majorStars || []).map(safeStar),
    minorStars: (p.minorStars || []).map(safeStar),
    adjectiveStars: (p.adjectiveStars || []).map(safeStar),
    changsheng12: p.changsheng12,
    boshi12: p.boshi12,
    jiangqian12: p.jiangqian12,
    suiqian12: p.suiqian12,
    decadal: p.decadal,
    ages: p.ages,
  };
}

function safeHoroscopeItem(item) {
  if (!item) return undefined;
  return {
    index: item.index,
    name: item.name,
    heavenlyStem: item.heavenlyStem,
    earthlyBranch: item.earthlyBranch,
    palaceNames: item.palaceNames,
    mutagen: item.mutagen,
    stars: safeStarGrid(item.stars),
  };
}

function safeHoroscope(h) {
  if (!h) return undefined;
  return {
    lunarDate: h.lunarDate,
    solarDate: h.solarDate,
    decadal: safeHoroscopeItem(h.decadal),
    age: h.age ? { ...safeHoroscopeItem(h.age), nominalAge: h.age.nominalAge } : undefined,
    yearly: h.yearly
      ? { ...safeHoroscopeItem(h.yearly), yearlyDecStar: h.yearly.yearlyDecStar }
      : undefined,
    monthly: safeHoroscopeItem(h.monthly),
    daily: safeHoroscopeItem(h.daily),
    hourly: safeHoroscopeItem(h.hourly),
  };
}

function safeAstrolabe($) {
  return {
    gender: $.gender,
    solarDate: $.solarDate,
    lunarDate: $.lunarDate,
    chineseDate: $.chineseDate,
    rawDates: undefined, // omit heavy internals
    time: $.time,
    timeRange: $.timeRange,
    sign: $.sign,
    zodiac: $.zodiac,
    earthlyBranchOfSoulPalace: $.earthlyBranchOfSoulPalace,
    earthlyBranchOfBodyPalace: $.earthlyBranchOfBodyPalace,
    soul: $.soul,
    body: $.body,
    fiveElementsClass: $.fiveElementsClass,
    palaces: ($.palaces || []).map(safePalace),
    copyright: $.copyright,
  };
}

(async function main() {
  try {
    const arg = process.argv[2];
    if (!arg) return fail("missing JSON option argument");

    let option;
    try {
      option = JSON.parse(arg);
    } catch (e) {
      return fail("invalid JSON option: " + e.message);
    }

    const iztroRoot = path.resolve(__dirname, "..", "lib");
    const iztro = require(iztroRoot);
    const { astro } = iztro;

    if (option.config) {
      astro.config(option.config);
    }

    // Generate astrolabe
    const chart = astro.withOptions(option);
    const astrolabe = safeAstrolabe(chart);

    // Attach horoscope at the same date/time index by default
    const horoscope = safeHoroscope(chart.horoscope(astrolabe.solarDate, option.timeIndex));

    const out = { astrolabe, horoscope };
    process.stdout.write(JSON.stringify(out));
  } catch (err) {
    fail(err && err.stack ? err.stack : String(err));
  }
})();

